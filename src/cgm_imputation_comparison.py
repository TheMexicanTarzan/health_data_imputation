"""
Real-CGM imputation-method comparison: pooled, hard-cluster, soft
mixture-of-experts (GMM), covariate-conditioned MICE, and a linear-
interpolation baseline, scored by RMSE against artificially-masked real
CGM points.

Pipeline order (see run_comparison): window -> mask -> re-extract routing
features from the MASKED window -> fit GMM -> route -> impute -> score.

Routing features (rc_log-style, via extract_routing_features) are always
recomputed from the masked window, never from the notebook's pre-existing
X_rc_log -- that matrix is built from each patient's full recording and
would let routing see data overlapping the exact points being masked and
imputed. Hard-cluster and soft mixture-of-experts routing come from ONE
shared fitted GaussianMixture (predict() for hard labels, predict_proba()
for soft responsibilities), so "hard" and "soft" differ only in how they
consume that one model's output, not in which model produced it.

Four of the five imputation variants share one engine (sklearn's
IterativeImputer), isolating the effect of routing/conditioning strategy
from imputer-algorithm choice:
    pooled              -- single fit, CGM columns only.
    hard_cluster         -- one fit per GMM-hard-label cluster, each patient
                            imputed via only their assigned cluster's fit.
    soft_moe             -- same per-cluster fits as hard_cluster, but every
                            patient's imputation is a GMM-responsibility-
                            weighted blend across ALL cluster fits.
    covariate_mice       -- single fit, CGM columns plus demographic/lab
                            covariates appended (sliced back out after).
The fifth, linear_interp, uses no fitting at all -- per-patient linear
interpolation between that patient's own nearest observed values, the
simplest possible baseline every other method needs to beat.

A sixth method, TWI (impute_twi / run_twi_on_existing), lives outside that
comparison entirely: it's not IterativeImputer-based and not compared via
run_comparison's routing/masking pipeline directly. Instead it's run on
the EXACT masked data an existing run_comparison() result already
produced (same window_masked, same mask, same routing-eligible patients),
via run_twi_on_existing -- the tightest apples-to-apples comparison
against the five methods above, without recomputing anything. TWI matches
rolling-window distributions before/after a cutoff via optimal transport
(imputation.py's already-implemented, synthetic-data-only _twi_single_curve,
reused here on real data for the first time) -- like linear_interp, no
cross-patient information at all, purely a within-patient method.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from src.feature_engineering import (
    GAP_BANDS,
    concatenate_days,
    segmented_dwt,
    segmented_energy_contributions,
)
from src.clusterability_test import _prepare_matrix
from src.residual_imputation import (
    prepare_residual_space,
    combine_local_and_model,
    restore,
    make_imputer,
)


# ---------------------------------------------------------------------------
# Windowing and masking
# ---------------------------------------------------------------------------

def extract_patient_window(
    df_dia_dia: pd.DataFrame,
    n_days: int = 7,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
    min_observed: int = 1,
) -> pd.DataFrame:
    """
    Each patient's first n_days *recorded* day-rows, concatenated end-to-end.

    Row-based, not calendar-based: day_col ("dia") ranges from -5 to 80 and
    is non-contiguous for many patients, so reindexing onto a calendar-day
    grid (the way concatenate_days fills within-patient gaps) would insert
    bogus fully-NaN placeholder days for anyone whose first week has an
    early recording gap. Taking the first n_days recorded rows as-is avoids
    that -- and since every patient contributes exactly n_days rows by
    construction, there is no cross-patient padding to trim afterward
    either (unlike concatenate_days's cohort-wide right-padding to the
    widest patient).

    Parameters
    ----------
    df_dia_dia : DataFrame
        One row per (patient, day). Must contain id_col, day_col, and the
        intraday columns named f"{value_prefix}{i:03d}".
    n_days : int
        Number of recorded day-rows to take per patient (default 7 -- the
        minimum any patient in this cohort has).
    min_observed : int
        Patients whose window has fewer than this many non-NaN cells are
        dropped (printed, mirroring this notebook's existing "Dropped ..."
        convention).

    Returns
    -------
    DataFrame indexed by id_col, columns "t0000".."t{n_days*n_steps-1}".
    """
    value_cols = sorted(
        (c for c in df_dia_dia.columns if c.startswith(value_prefix)),
        key=lambda c: int(c[len(value_prefix):]),
    )
    n_steps = len(value_cols)
    width = max(4, len(str(n_days * n_steps - 1)))
    columns = [f"t{i:0{width}d}" for i in range(n_days * n_steps)]

    rows = {}
    dropped = []
    for pt_id, group in df_dia_dia.groupby(id_col, sort=True):
        window = group.sort_values(day_col).head(n_days)[value_cols].to_numpy().reshape(-1)
        if window.size < n_days * n_steps:
            # Fewer than n_days recorded rows at all; not expected in this
            # cohort (minimum is exactly n_days=7) but handled defensively
            # so the returned matrix stays rectangular.
            padded = np.full(n_days * n_steps, np.nan)
            padded[: window.size] = window
            window = padded
        n_obs = int(np.isfinite(window).sum())
        if n_obs < min_observed:
            dropped.append((pt_id, n_obs))
            continue
        rows[pt_id] = window

    if dropped:
        print(f"Dropped {len(dropped)} patient(s) with < {min_observed} observed "
              f"cell(s) in their first {n_days}-day window: {dropped}")

    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis(id_col)


def mask_observed_fraction(
    window: pd.DataFrame,
    frac: float = 0.2,
    scheme: str = "bernoulli",
    seed: int | None = None,
    gap_length_pool: np.ndarray | None = None,
    max_attempts_per_row: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Artificially remove a fraction of the currently-observed cells in window.

    Real (pre-existing) NaNs are never touched and never appear in the
    returned mask -- there's no ground truth for them, so they can't be
    scored and shouldn't be conflated with the artificial removals.

    Parameters
    ----------
    window : DataFrame
        Patient x time-step matrix, e.g. from extract_patient_window.
    frac : float
        Target fraction of each row's OWN observed cells to remove.
    scheme : {"bernoulli", "gap"}
        "bernoulli": each observed cell removed independently with
            probability frac.
        "gap": repeatedly places a contiguous run (length drawn with
            replacement from gap_length_pool) at a random start position,
            marking its *observed* sub-cells as removed (a run can
            straddle a real gap; only the observed cells within it count),
            until ~frac * n_observed cells in that row are removed or
            max_attempts_per_row placements are tried.
    gap_length_pool : ndarray or None
        Required when scheme="gap" -- see _sample_real_gap_lengths.

    Returns
    -------
    (window_masked, mask) : both DataFrames, same shape/index/columns as
    window. mask is boolean, True only at cells that were observed in
    window and got artificially removed.
    """
    if scheme not in ("bernoulli", "gap"):
        raise ValueError(f"scheme must be 'bernoulli' or 'gap', got {scheme!r}")
    if scheme == "gap" and (gap_length_pool is None or len(gap_length_pool) == 0):
        raise ValueError("scheme='gap' requires a non-empty gap_length_pool")

    rng = np.random.default_rng(seed)
    observed = window.notna().to_numpy()
    n, T = window.shape

    if scheme == "bernoulli":
        mask = (rng.random((n, T)) < frac) & observed
    else:
        mask = np.zeros((n, T), dtype=bool)
        for i in range(n):
            n_obs = int(observed[i].sum())
            if n_obs == 0:
                continue
            target = int(round(frac * n_obs))
            attempts = 0
            while int(mask[i].sum()) < target and attempts < max_attempts_per_row:
                # gap_length_pool is drawn from full, up-to-59-day recordings
                # and is heavily right-skewed (a real multi-day sensor-off
                # period can be thousands of steps) -- clipping only to T
                # would let a single placement blow straight through the
                # row's whole masking budget in one draw. Capping to the
                # REMAINING budget keeps the total masked fraction close to
                # `frac` (the same target the bernoulli scheme hits), at the
                # cost of truncating some long real gaps to whatever budget
                # is left -- an acceptable trade for a fair, comparable
                # ablation against the bernoulli scheme's masked fraction.
                remaining = target - int(mask[i].sum())
                length = int(rng.choice(gap_length_pool))
                length = max(1, min(length, remaining, T))
                start = int(rng.integers(0, T - length + 1))
                span = slice(start, start + length)
                mask[i, span] |= observed[i, span]
                attempts += 1
            if int(mask[i].sum()) < target:
                print(f"Warning: row {window.index[i]} only reached "
                      f"{int(mask[i].sum())}/{target} masked cells after "
                      f"{max_attempts_per_row} gap placements.")

    mask_df = pd.DataFrame(mask, index=window.index, columns=window.columns)
    window_masked = window.mask(mask_df)
    return window_masked, mask_df


def _sample_real_gap_lengths(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
) -> np.ndarray:
    """
    Cohort-wide pool of real NaN-run lengths, for bootstrapping scheme="gap".

    Concatenates the full cohort (concatenate_days) and run-length-encodes
    each patient's NaN pattern (same diff-based technique as
    feature_engineering._missingness_facets), pooling every real gap-run
    length across the cohort into one empirical distribution.

    Returns
    -------
    1-D ndarray of positive ints, one entry per real gap-run found.
    """
    concat = concatenate_days(df_dia_dia, id_col=id_col, day_col=day_col, value_prefix=value_prefix)
    lengths = []
    for _, row in concat.iterrows():
        isnan = row.isna().to_numpy()
        if not isnan.any() or isnan.all():
            continue
        change = np.flatnonzero(np.diff(isnan)) + 1
        run_starts = np.concatenate(([0], change))
        run_ends = np.concatenate((change, [isnan.size]))
        run_is_nan = isnan[run_starts]
        lengths.extend((run_ends - run_starts)[run_is_nan].tolist())
    return np.array(lengths, dtype=int)


# ---------------------------------------------------------------------------
# Leak-safe routing
# ---------------------------------------------------------------------------

def extract_routing_features(
    window_masked: pd.DataFrame,
    wavelet: str = "haar",
    level: int = 8,
    max_gap: int = 10,
) -> pd.DataFrame:
    """
    Leak-safe rc_log re-extraction, from the masked window only.

    Runs the same segmented_dwt + segmented_energy_contributions(log=True)
    pipeline used to build the notebook's X_rc_log, but on window_masked --
    which reflects only what's genuinely observed after artificial masking
    -- rather than each patient's full, much longer recording. This is what
    keeps GMM routing leak-safe: it never sees data overlapping the points
    being masked and imputed.

    A short window (2016 steps vs. up to ~59 days originally) plus
    artificial masking on top of real gaps means more patients than the
    original 8 can end up with no segment reaching min_segment_len=2**level
    -- those are dropped here (printed), same convention as the notebook's
    "Dropped X_rc rows: [...]".

    A row is also dropped when a level's energy share is exactly 0 -- a
    perfectly flat decomposable stretch, whose logit is -inf. The notebooks
    drop those rows the same way (``np.isfinite`` catches both); the 7-day
    first windows of ``run_comparison`` never contain one, but shorter or
    later windows (a sensor pinned at its ceiling for hours) can.

    Returns
    -------
    DataFrame indexed like window_masked (routing-eligible patients only),
    columns "cD_{level}".."cD_1".
    """
    dwt = segmented_dwt(window_masked, wavelet=wavelet, level=level, max_gap=max_gap)
    X = segmented_energy_contributions(dwt, log=True)
    usable = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    dropped = X.index[~usable].tolist()
    if dropped:
        print(f"Dropped {len(dropped)} patient(s) with no decomposable segment "
              f"(or only a perfectly flat one) in their masked window: {dropped}")
    return X[usable]


def fit_gmm_routing(routing_features: pd.DataFrame, k: int = 2, random_state: int = 42) -> dict:
    """
    One shared GaussianMixture, fit on routing_features. Hard labels
    (predict()) and soft responsibilities (predict_proba()) both come from
    this same fitted object, so "hard" is literally the argmax of "soft"
    rather than a different model's opinion.

    Returns
    -------
    dict: "hard_labels" (pd.Series[index]->int), "responsibilities"
    (DataFrame[index x k], columns "resp_0".."resp_{k-1}"), "gmm" (the
    fitted GaussianMixture).
    """
    Xs, index = _prepare_matrix(routing_features)
    gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=random_state)
    gmm.fit(Xs)
    hard_labels = pd.Series(gmm.predict(Xs), index=index, name="cluster")
    responsibilities = pd.DataFrame(
        gmm.predict_proba(Xs), index=index, columns=[f"resp_{c}" for c in range(k)]
    )
    return {"hard_labels": hard_labels, "responsibilities": responsibilities, "gmm": gmm}


# ---------------------------------------------------------------------------
# Covariates
# ---------------------------------------------------------------------------

DEFAULT_DEMO_COLS = ("Gender", "T1DDiagAge", "DaysWkEx")


def build_covariate_matrix(
    df_demo_life: pd.DataFrame,
    df_sample_wide_numeric: pd.DataFrame,
    patient_index,
    demo_cols=DEFAULT_DEMO_COLS,
) -> pd.DataFrame:
    """
    Demographic columns plus every lab analyte, reindexed onto patient_index.

    Gender is numeric-encoded since IterativeImputer needs an all-numeric
    design matrix. Residual NaNs are left for the imputer to fill jointly
    with the CGM columns rather than pre-imputed separately.

    `demo_cols` defaults to Dataset 1's triple. Dataset 2's demographics
    file shares none of those names -- its age column is age *now* rather
    than age at diagnosis -- so it passes its own, or bypasses this
    entirely by handing `run_comparison` a ready-made `covariates` frame.
    """
    demo_cols = list(demo_cols)
    demo = df_demo_life.set_index("PtID")[demo_cols]
    if "Gender" in demo.columns and not pd.api.types.is_numeric_dtype(demo["Gender"]):
        demo = demo.assign(Gender=(demo["Gender"] == "M").astype(float))
    covariates = demo.join(df_sample_wide_numeric, how="left")
    return covariates.reindex(patient_index)


# ---------------------------------------------------------------------------
# Shared imputer engine
# ---------------------------------------------------------------------------

def _fit_transform_iterative(
    matrix: pd.DataFrame, max_iter: int = 5, n_nearest_features: int | None = 10,
    initial_strategy: str = "mean", random_state: int = 42,
    seed: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    IterativeImputer.fit_transform, guarding against all-NaN columns.

    `seed` supplies the round-0 fill instead of the per-column mean; see
    :class:`~src.residual_imputation.SeededIterativeImputer`. It is aligned
    onto the surviving columns here rather than by the caller, so a column
    dropped for being all-NaN cannot silently misalign the seed.

    Some time-step columns are genuinely 100% missing across the whole fit
    set (confirmed: 7 columns even in the full 198-patient, pre-masking
    window -- likely a sensor-warmup convention on patients' first recorded
    day; more can appear after artificial masking or in a small subset).
    IterativeImputer silently drops such columns from its output rather
    than raising, which would otherwise misalign the returned array's
    shape against matrix's. They're excluded from the fit here and
    reinserted as all-NaN afterward -- there's genuinely no information to
    impute them from.
    """
    usable = matrix.columns[~matrix.isna().all()]
    n_excluded = matrix.shape[1] - len(usable)
    if n_excluded > 0:
        print(f"_fit_transform_iterative: {n_excluded} column(s) have zero observed "
              f"values in this fit set and will stay NaN in the output.")

    imputer = make_imputer(
        max_iter=max_iter, n_nearest_features=n_nearest_features,
        initial_strategy=initial_strategy, random_state=random_state,
        seed_matrix=None if seed is None else seed.reindex(
            index=matrix.index, columns=usable).to_numpy(dtype=float),
    )
    imputed_usable = imputer.fit_transform(matrix[usable])
    result = pd.DataFrame(np.nan, index=matrix.index, columns=matrix.columns)
    result[usable] = imputed_usable
    return result


def impute_pooled(window_masked: pd.DataFrame, **kw) -> pd.DataFrame:
    """Single IterativeImputer, CGM columns only -- no clusters, no covariates."""
    return _fit_transform_iterative(window_masked, **kw)


def impute_residual_only(context: dict) -> pd.DataFrame:
    """
    The residual pipeline with no chained equations at all: structural
    surface plus the two-anchor local BLUP, nothing else.

    Present as a method in its own right because on this cohort it is the
    strongest of them -- MICE run on top of this seed makes it worse, not
    better (see :func:`~src.residual_imputation.combine_local_and_model`).
    Having it in the comparison table is what makes that claim checkable
    rather than a remark in a docstring.
    """
    return restore(context["seed"], context)


def fit_cluster_residual_contexts(
    window_masked: pd.DataFrame,
    covariates: pd.DataFrame | None,
    dynamics: pd.DataFrame | None,
    hard_labels: pd.Series,
    **kw,
) -> dict:
    """
    One residual context per cluster -- a mixture of experts, one layer down.

    `residual_only` is the strongest method in this comparison and it is
    *entirely* cross-patient in its pooled parts: the covariate regressions
    behind the structural surface, the registered diurnal template, the
    cohort fallbacks, and the donor pool the decay length is borrowed from
    all read the whole cohort. `hard_cluster` and `soft_moe` do not touch
    any of that -- by construction they share one residual context with
    `pooled` and differ only in the chained-equations step layered on top.
    So the question of whether latent-group routing helps has never actually
    been asked of the part of the pipeline that carries the cross-patient
    information. These two methods ask it.

    Each cluster's expert is `prepare_residual_space` with
    `fit_index` set to that cluster's members, which estimates the pooled
    structure from the cluster alone while still producing a surface and a
    seed for *every* patient. That second half is what makes a soft mixture
    possible: every expert can score every patient, so responsibilities have
    something to weight. Per-patient quantities are untouched by the split,
    as they never involved other patients to begin with.

    Returns
    -------
    dict mapping cluster label -> the context dict from
    :func:`~src.residual_imputation.prepare_residual_space`.
    """
    contexts = {}
    for k in sorted(hard_labels.unique()):
        members = window_masked.index.intersection(hard_labels.index[hard_labels == k])
        if len(members) < 10:
            print(f"Warning: cluster {k} has only {len(members)} member(s) -- its "
                  f"residual expert's pooled estimates may be poorly conditioned.")
        contexts[k] = prepare_residual_space(
            window_masked, covariates, dynamics, fit_index=members, **kw
        )
    return contexts


def get_residual_candidates(contexts: dict) -> dict:
    """
    Every patient's `residual_only` prediction under every cluster's expert.

    The analogue of :func:`get_cluster_candidates` for the residual
    pipeline, and consumed by the same two combiners -- so
    `residual_hard_cluster` / `residual_soft_moe` differ from
    `hard_cluster` / `soft_moe` only in *what* is being routed, not in how
    the routing is applied.
    """
    return {k: restore(ctx["seed"], ctx) for k, ctx in contexts.items()}


def impute_covariate_conditioned(
    window_masked: pd.DataFrame, covariates: pd.DataFrame, cgm_cols, **kw
) -> pd.DataFrame:
    """Single pooled IterativeImputer fit on [CGM | covariates]; CGM columns sliced back out."""
    covariates = covariates.reindex(window_masked.index)
    augmented = pd.concat([window_masked, covariates], axis=1)
    seed = kw.pop("seed", None)
    if seed is not None:
        # The covariate block seeds from its own observed values; sklearn's
        # per-column mean still fills the handful that are missing.
        seed = pd.concat([seed.reindex(window_masked.index), covariates], axis=1)
    imputed = _fit_transform_iterative(augmented, seed=seed, **kw)
    return imputed[cgm_cols]


def impute_linear_interp(window_masked: pd.DataFrame) -> pd.DataFrame:
    """
    Per-patient linear interpolation -- the simplest possible baseline.

    Fills each NaN by linearly interpolating between that patient's own
    nearest surrounding observed values, independently per row. Unlike the
    other methods here, this uses no cross-patient or cross-column fitting
    at all (same technique as imputation.py's _interp, via np.interp):
    every one of the IterativeImputer-based methods needs to beat this to
    justify its added complexity.

    A position before the first / after the last observed value in a row
    is flat-extrapolated to that nearest observed value (np.interp's
    standard behavior) rather than linearly extrapolated beyond the data,
    avoiding wild extrapolation at the edges of a patient's own record. A
    patient with zero observed values in their masked window has nothing
    to interpolate between and is returned as an all-NaN row -- masked_rmse
    already excludes NaN predictions from scoring rather than letting them
    poison the average, so this needs no special-casing elsewhere.
    """
    result = window_masked.copy()
    x_full = np.arange(window_masked.shape[1])
    for pid, row in window_masked.iterrows():
        y = row.to_numpy(dtype=float)
        valid = ~np.isnan(y)
        if not valid.any():
            continue
        result.loc[pid] = np.interp(x_full, x_full[valid], y[valid])
    return result


def impute_twi(
    window_masked: pd.DataFrame,
    p: int = 5, n1: int | None = None, reg: float = 0.1, tol: float = 1e-4, max_iter: int = 100,
    normalize: bool = False,
) -> pd.DataFrame:
    """
    Temporal Wasserstein Imputation (TWI), per patient independently.

    Unlike every method above (including linear_interp, which is at least
    initialized the same way), TWI uses no cross-patient information at
    all: it fills a patient's own gaps by matching rolling-window
    distributions from before/after a cutoff via entropy-regularized
    optimal transport, iterating past the linear-interpolation values it
    starts from (imputation._twi_single_curve does this internally). It's
    already implemented and validated on synthetic curves in
    imputation.py/lg_twi_impute; this is the first time it's run on real
    CGM windows, reusing that same per-curve routine rather than
    reimplementing it -- parameters here match lg_twi_impute's own
    defaults (p, reg, tol, max_iter).

    imputation.py has heavy, TWI-irrelevant top-level imports (hapc,
    hyperimpute, optional cupy) -- deferred to a local import here so
    importing this module doesn't require them unless impute_twi is
    actually called.

    Parameters
    ----------
    p : int
        Rolling-window (embedding) dimension (default 5).
    n1 : int or None
        Cutoff time index splitting each patient's window into pre/post
        segments whose rolling-window distributions get matched. Defaults
        to the window's own midpoint (T // 2).
    reg, tol, max_iter
        Entropy regularization, convergence tolerance, and max alternating-
        minimization iterations for the Sinkhorn solver -- see
        imputation._twi_single_curve.
    normalize : bool
        Z-score each patient's own OBSERVED values (mean/std computed with
        NaN skipped, so only what's actually available after masking --
        no leakage) before running TWI, then un-scale the result
        afterward (default False -- see below for why, despite the
        seemingly obvious motivation). TWI's cost matrix is squared
        Euclidean distance between raw rolling-window values; at CGM's
        actual 40-400 mg/dL scale, reg=0.1 (presumably tuned against much
        smaller-magnitude synthetic data) makes the Sinkhorn kernel
        exp(-cost/reg) underflow to zero for essentially any nonzero
        distance -- confirmed empirically: every single patient in the
        cohort hit Sinkhorn numerical-instability warnings at reg=0.1
        unnormalized. That degeneracy turned out to be *harmless in
        practice*, though: it collapses the OT refinement into
        effectively a no-op on top of the linear-interpolation
        initialization, landing TWI within ~0.003 RMSE of plain
        linear_interp cohort-wide -- not a real win over interpolation,
        but not a loss either, and it runs in the same few-minutes-per-
        cohort ballpark as the other methods here.

        normalize=True does fix the numerical degeneracy -- tested at
        reg in {0.1, 1.0, 5.0} on a real subset, instability incidence
        drops and the solver visibly does real optimization work instead
        of failing fast. But the properly-functioning result is WORSE,
        not better: RMSE came out 7-9x higher than linear_interp across
        all three reg values (32-38 vs ~4.3), and 6-20x slower (the
        solver takes far more iterations to converge once it isn't
        degenerating). That's evidence of a structural mismatch, not a
        scaling issue: TWI's single global pre/post-cutoff split (first
        half of the window vs. second half) doesn't respect CGM's actual
        ~daily periodicity, and the method was likely validated against
        curve_generator's smooth monotonic/quadratic trends -- a
        genuinely different regime from noisy, cyclic real glucose data.
        Kept as an option (correctly implemented, per-patient, no
        cross-patient leakage) for further structural experimentation
        (e.g. a periodicity-aware cutoff), not because it's currently
        recommended.

    Returns
    -------
    DataFrame, same shape/index/columns as window_masked. Parallelized
    across patients (joblib, all cores) -- ~2-3s/patient sequential, so
    this matters at cohort scale. Prints a one-line count of how many
    patients' Sinkhorn solve hit numerical instability (POT's internal
    per-iteration warnings are suppressed per-patient rather than left to
    print directly -- at cohort scale they can fire dozens of times each
    and would otherwise flood the notebook with noise that doesn't carry
    per-patient information anyway; the aggregate count does).
    """
    from joblib import Parallel, delayed

    if normalize:
        mean = window_masked.mean(axis=1, skipna=True).fillna(0.0)
        std = window_masked.std(axis=1, skipna=True).replace(0, np.nan).fillna(1.0)
        scaled = window_masked.sub(mean, axis=0).div(std, axis=0)
    else:
        scaled = window_masked
        mean = pd.Series(0.0, index=window_masked.index)
        std = pd.Series(1.0, index=window_masked.index)

    outputs = Parallel(n_jobs=-1, backend="loky")(
        delayed(_twi_single_curve_quiet)(
            scaled.loc[pid].to_numpy(dtype=float), p=p, n1=n1, reg=reg, tol=tol, max_iter=max_iter
        )
        for pid in scaled.index
    )
    filled_scaled = np.array([o[0] for o in outputs])
    n_unstable = sum(o[1] for o in outputs)
    if n_unstable > 0:
        print(f"impute_twi: {n_unstable}/{len(outputs)} patient(s) triggered numerical "
              f"warnings in the Sinkhorn solver (results still finite -- a sign reg={reg} "
              f"may be poorly scaled for those patients' cost matrices, not a failure).")

    filled_scaled_df = pd.DataFrame(filled_scaled, index=window_masked.index, columns=window_masked.columns)
    return filled_scaled_df.mul(std, axis=0).add(mean, axis=0) if normalize else filled_scaled_df


def _twi_single_curve_quiet(y: np.ndarray, **kw) -> tuple[np.ndarray, bool]:
    """
    Runs imputation._twi_single_curve with its internal Sinkhorn warnings
    captured instead of printed, returning (filled_curve, had_warning) so
    impute_twi can report one clean aggregate count instead of raw,
    repeated per-iteration noise. Module-level (not nested in impute_twi)
    because joblib's loky backend pickles the delayed callable to run it
    in a separate process, and closures don't pickle reliably.
    """
    import warnings
    from src.imputation import _twi_single_curve

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        filled = _twi_single_curve(y, **kw)
    return filled, len(caught) > 0


def run_twi_on_existing(comparison_result: dict, **twi_kw) -> dict:
    """
    Runs TWI on the exact same masked data a prior run_comparison() call
    already produced (e.g. Section 4's comparison_bernoulli/comparison_gap)
    -- not just the same patient count, the literal same window_masked and
    mask -- restricted to that call's routing-eligible patients so the
    comparison against MICE's methods is the tightest apples-to-apples
    comparison available (identical masked cells, not a fresh random draw).

    Parameters
    ----------
    comparison_result : dict
        A run_comparison() return value.
    **twi_kw
        Passed through to impute_twi (p, n1, reg, tol, max_iter).

    Returns
    -------
    dict: "results" (={"twi": <DataFrame>}, same shape as run_comparison's
    "results" so it can be merged with it directly), "overall_rmse",
    "per_patient_rmse".
    """
    eligible = comparison_result["routing"]["hard_labels"].index
    window_masked = comparison_result["window_masked"].loc[eligible]
    twi_imputed = impute_twi(window_masked, **twi_kw)

    results = {"twi": twi_imputed}
    overall_df, per_patient_df = summarize_rmse(comparison_result["window"], comparison_result["mask"], results)
    return {"results": results, "overall_rmse": overall_df, "per_patient_rmse": per_patient_df}


def fit_cluster_imputers(
    window_masked: pd.DataFrame, hard_labels: pd.Series,
    max_iter: int = 5, n_nearest_features: int | None = 10,
    initial_strategy: str = "mean", random_state: int = 42,
    seed: pd.DataFrame | None = None,
) -> dict:
    """
    One IterativeImputer per cluster, fit ONLY (no transform yet).

    Every cluster's fit -- and the later .transform() calls in
    get_cluster_candidates -- must use the exact same column set, since
    sklearn requires .transform()'s input to match .fit()'s feature count
    exactly. A column that's all-NaN in the full window_masked, or within
    any single cluster's own member subset, is therefore excluded
    everywhere (not just for the cluster where it happens to be empty) --
    see _fit_transform_iterative for why IterativeImputer can't be trusted
    to handle all-NaN columns on its own.

    Returns
    -------
    dict: "imputers" (dict[int, IterativeImputer]), "usable_columns"
    (Index -- the common column set every imputer here was fit on).
    """
    usable_mask = ~window_masked.isna().all()
    cluster_members = {}
    for k in sorted(hard_labels.unique()):
        members = window_masked.index.intersection(hard_labels.index[hard_labels == k])
        cluster_members[k] = members
        usable_mask &= ~window_masked.loc[members].isna().all()
    usable = window_masked.columns[usable_mask]

    n_excluded = window_masked.shape[1] - len(usable)
    if n_excluded > 0:
        print(f"fit_cluster_imputers: excluding {n_excluded} column(s) with zero "
              f"observed values in the full set or in at least one cluster.")

    imputers = {}
    for k, members in cluster_members.items():
        subset = window_masked.loc[members, usable]
        if len(subset) < 10:
            print(f"Warning: cluster {k} has only {len(subset)} member(s) -- "
                  f"its per-column regressions may be poorly conditioned.")
        imputer = make_imputer(
            max_iter=max_iter, n_nearest_features=n_nearest_features,
            initial_strategy=initial_strategy, random_state=random_state,
            seed_matrix=None if seed is None else
            seed.reindex(index=members, columns=usable).to_numpy(dtype=float),
        )
        imputer.fit(subset)
        imputers[k] = imputer
    return {"imputers": imputers, "usable_columns": usable, "seed": seed}


def get_cluster_candidates(window_masked: pd.DataFrame, cluster_fit_result: dict) -> dict:
    """
    Every patient in window_masked, transformed through EVERY fitted
    cluster imputer, using fit_cluster_imputers's shared usable_columns.
    Excluded (all-NaN-somewhere) columns stay NaN in every candidate.
    """
    imputers = cluster_fit_result["imputers"]
    usable = cluster_fit_result["usable_columns"]
    seed = cluster_fit_result.get("seed")
    candidates = {}
    for k, imputer in imputers.items():
        # Re-point the seed at the full patient set: fit saw only this
        # cluster's members, transform sees everyone.
        imputer.seed_ = (None if seed is None else
                         seed.reindex(index=window_masked.index,
                                      columns=usable).to_numpy(dtype=float))
        imputed_usable = imputer.transform(window_masked[usable])
        result = pd.DataFrame(np.nan, index=window_masked.index, columns=window_masked.columns)
        result[usable] = imputed_usable
        candidates[k] = result
    return candidates


def combine_hard_cluster(candidates: dict, hard_labels: pd.Series) -> pd.DataFrame:
    """Each patient's row from ONLY their assigned cluster's candidate."""
    any_candidate = next(iter(candidates.values()))
    result = pd.DataFrame(index=any_candidate.index, columns=any_candidate.columns, dtype=float)
    for k, candidate in candidates.items():
        members = hard_labels.index[hard_labels == k].intersection(result.index)
        result.loc[members] = candidate.loc[members]
    return result


def combine_soft_moe(candidates: dict, responsibilities: pd.DataFrame) -> pd.DataFrame:
    """
    Responsibility-weighted average across the same K candidates -- no
    extra imputer fits.

    A cluster whose candidate is NaN at some cell (an excluded column --
    see fit_cluster_imputers) is treated as "this cluster has no opinion
    here," not "this cluster predicts 0": its weight is dropped from the
    average at that cell and the remaining clusters' weights are
    renormalized to sum to 1 there. If every cluster is NaN at a cell, the
    result stays NaN (nothing to blend), matching combine_hard_cluster's
    behavior for the same cell instead of silently flattening to 0 --
    a plain weighted np.add with fill_value=0.0 would otherwise treat a
    missing prediction as a confident "predict 0," which is exactly wrong
    for a physical quantity like glucose.
    """
    any_candidate = next(iter(candidates.values()))
    index, columns = any_candidate.index, any_candidate.columns

    weighted_sum = pd.DataFrame(0.0, index=index, columns=columns)
    weight_total = pd.DataFrame(0.0, index=index, columns=columns)
    for k, candidate in candidates.items():
        candidate = candidate.reindex(index=index, columns=columns)
        valid = candidate.notna()
        w = responsibilities.loc[index, f"resp_{k}"]
        weighted_sum += candidate.where(valid, 0.0).mul(w, axis=0)
        weight_total += valid.mul(w, axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        result = weighted_sum / weight_total
    result[weight_total == 0] = np.nan
    return result


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def masked_rmse(window_true: pd.DataFrame, imputed: pd.DataFrame, mask: pd.DataFrame) -> tuple[float, pd.Series]:
    """
    Root-mean-squared error at masked positions only.

    Aligns onto the intersection of window_true's and imputed's index first
    -- imputed may cover a smaller patient set (e.g. hard-cluster/soft-MoE
    restricted to routing-eligible patients); patients absent from imputed
    are excluded, not treated as zero error.

    A masked cell whose prediction is itself NaN (e.g. a column excluded by
    _fit_transform_iterative/fit_cluster_imputers for having zero observed
    values somewhere in the fit set) is excluded from scoring rather than
    poisoning the whole average -- a single NaN would otherwise propagate
    through np.mean and silently turn the entire method's RMSE into NaN,
    hiding every other, perfectly valid, comparison. The count of such
    cells is printed so this stays visible rather than silently dropped.

    Returns
    -------
    (overall_rmse, per_patient_rmse) -- overall_rmse is a single float
    pooled across all scoreable masked cells in the aligned set;
    per_patient_rmse is a Series covering only patients with at least one
    scoreable masked cell.
    """
    common_index = window_true.index.intersection(imputed.index)
    true = window_true.loc[common_index]
    pred = imputed.loc[common_index, true.columns]
    m = mask.loc[common_index, true.columns].to_numpy()

    diff2 = (true.to_numpy() - pred.to_numpy()) ** 2
    scoreable = m & ~pred.isna().to_numpy()
    n_unscoreable = int(m.sum() - scoreable.sum())
    if n_unscoreable > 0:
        print(f"masked_rmse: {n_unscoreable} masked cell(s) had no prediction "
              f"(NaN) and were excluded from scoring.")

    overall_rmse = float(np.sqrt(diff2[scoreable].mean())) if scoreable.any() else float("nan")

    per_patient_vals, per_patient_idx = [], []
    for i, pid in enumerate(common_index):
        row_mask = scoreable[i]
        if row_mask.any():
            per_patient_vals.append(float(np.sqrt(diff2[i, row_mask].mean())))
            per_patient_idx.append(pid)

    return overall_rmse, pd.Series(per_patient_vals, index=per_patient_idx)


def summarize_rmse(
    window_true: pd.DataFrame, mask: pd.DataFrame, results: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    (overall_df, per_patient_df) across every method in results.

    overall_df: one row per method, columns "rmse", "n_patients",
    "n_masked_cells" (how many artificially-removed cells this method's
    patient set covers), "n_scored_cells" (how many of those actually had
    a non-NaN prediction and counted toward rmse -- see masked_rmse for why
    these can differ). per_patient_df: PtID x method matrix of per-patient
    RMSE (NaN where a method didn't score that patient at all).
    """
    overall_rows = []
    per_patient_cols = {}
    for name, imputed in results.items():
        rmse, per_patient = masked_rmse(window_true, imputed, mask)
        common_index = window_true.index.intersection(imputed.index)
        m = mask.loc[common_index].to_numpy()
        n_masked = int(m.sum())
        scoreable = m & ~imputed.loc[common_index, window_true.columns].isna().to_numpy()
        overall_rows.append({
            "method": name, "rmse": rmse, "n_patients": len(per_patient),
            "n_masked_cells": n_masked, "n_scored_cells": int(scoreable.sum()),
        })
        per_patient_cols[name] = per_patient
    overall_df = pd.DataFrame(overall_rows).set_index("method")
    per_patient_df = pd.DataFrame(per_patient_cols)
    return overall_df, per_patient_df


def plot_rmse_boxplot(per_patient_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    data = [per_patient_df[col].dropna().to_numpy() for col in per_patient_df.columns]
    ax.boxplot(data, tick_labels=list(per_patient_df.columns), showfliers=False)
    rng = np.random.default_rng(0)
    for i, col in enumerate(per_patient_df.columns, start=1):
        y = per_patient_df[col].dropna().to_numpy()
        x = rng.normal(i, 0.04, size=len(y))
        ax.scatter(x, y, alpha=0.3, s=10, color="steelblue")
    ax.set_ylabel("Per-patient RMSE (mg/dL)")
    fig.suptitle("Imputation RMSE by method", fontsize=13, fontweight="bold")
    return fig


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

def select_panel_patients(
    hard_labels: pd.Series, responsibilities: pd.DataFrame,
    n: int = 5, strategy: str = "diverse", seed: int | None = None,
) -> list:
    """
    strategy="random": simple random sample.
    strategy="diverse": most cluster-0-typical patient, most cluster-1-
        typical patient, then patients closest to 0.5 responsibility (the
        "boundary" cases most likely to show hard vs. soft diverging),
        filling any remainder randomly.
    """
    rng = np.random.default_rng(seed)
    index = hard_labels.index

    if strategy == "random":
        return list(rng.choice(index, size=min(n, len(index)), replace=False))
    if strategy != "diverse":
        raise ValueError(f"strategy must be 'random' or 'diverse', got {strategy!r}")

    resp0 = responsibilities.loc[index].iloc[:, 0]
    picks = [resp0.idxmax(), resp0.idxmin()]

    remaining = index.difference(picks)
    boundary_order = (resp0.loc[remaining] - 0.5).abs().sort_values().index
    for pid in boundary_order:
        if len(picks) >= n:
            break
        picks.append(pid)

    remaining = index.difference(picks)
    while len(picks) < n and len(remaining) > 0:
        pid = rng.choice(remaining)
        picks.append(pid)
        remaining = remaining.difference([pid])

    return picks[:n]


def plot_imputation_panel(
    window_true: pd.DataFrame, results: dict, patient_ids: list,
    n_days: int = 7, steps_per_day: int = 288, days: int | None = None,
):
    """
    5x1 (or len(patient_ids)x1) panel: truth backdrop + each method's full
    output row, plotted as-is. No manual observed/imputed blending needed --
    IterativeImputer never alters already-observed cells, so a method's
    output row already IS "truth at observed positions, imputed value at
    every NaN position (both artificial mask and genuine real gaps)".

    Parameters
    ----------
    n_days : int
        Total days window_true/results were windowed to upstream (e.g. via
        extract_patient_window / run_comparison's own n_days) -- describes
        the data's actual width, n_days * steps_per_day columns.
    days : int or None
        How many of those days to actually display, counted from the
        start of the window (e.g. days=3 zooms into just the first 3 of a
        7-day window). None (default) shows all n_days -- the previous,
        only behavior. This zooms into data already in window_true/results
        without recomputing anything; there's no equivalent way to zoom
        OUT past n_days here, since no more data exists past that point --
        that requires re-running run_comparison with a larger n_days.
    """
    if days is None:
        days = n_days
    if days > n_days:
        raise ValueError(
            f"days ({days}) can't exceed n_days ({n_days}) -- there's no more "
            f"data to show past what window_true was windowed to; re-run "
            f"run_comparison with a larger n_days to see more."
        )

    n = len(patient_ids)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3.2 * n), squeeze=False, constrained_layout=True)
    fig.suptitle(f"Real vs. imputed CGM curves ({days} of {n_days} concatenated days)",
                 fontsize=13, fontweight="bold")

    # 10 colors -- headroom past today's 9 methods (4 MICE-routed, 3
    # residual-routed, linear_interp, TWI). Wrapping is raised rather than
    # silently applied: two methods sharing a colour in a per-patient panel
    # is not a cosmetic problem, it makes the figure say something false.
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
               "#8c564b", "#17becf", "#bcbd22", "#e377c2", "#7f7f7f"]
    if len(results) > len(palette):
        raise ValueError(
            f"plot_imputation_panel has {len(palette)} colours for "
            f"{len(results)} methods. Pass a subset of `results`, or extend "
            f"the palette with a hue distinct from the existing ones."
        )
    colors = {name: palette[i] for i, name in enumerate(results.keys())}

    n_steps = days * steps_per_day
    t = np.arange(n_steps)
    for row, pid in enumerate(patient_ids):
        ax = axes[row, 0]
        ax.plot(t, window_true.loc[pid].to_numpy()[:n_steps], color="black", lw=1.3, alpha=1.0, label="truth")
        for name, imputed in results.items():
            if pid in imputed.index:
                ax.plot(t, imputed.loc[pid].to_numpy()[:n_steps], color=colors[name], lw=0.9, alpha=0.5, label=name)
        for d in range(1, days):
            ax.axvline(d * steps_per_day, color="gray", linestyle="--", linewidth=0.6)
        ax.set_title(f"PtID {pid}", fontsize=10)
        ax.set_ylabel("CGM (mg/dL)")

    # Axes-level legend on the first subplot, not fig.legend -- keeps it out
    # of the suptitle's way and lets constrained_layout account for it.
    axes[0, 0].legend(loc="upper right", fontsize=8, ncol=1 + len(results), framealpha=0.9)

    axes[-1, 0].set_xlabel(f"Time step (5-min intervals, {days} days)")
    return fig


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_comparison(
    df_dia_dia: pd.DataFrame,
    df_demo_life: pd.DataFrame | None = None,
    df_sample_wide_numeric: pd.DataFrame | None = None,
    covariates: pd.DataFrame | None = None,
    demo_cols=DEFAULT_DEMO_COLS,
    n_days: int = 7,
    mask_frac: float = 0.2,
    mask_scheme: str = "bernoulli",
    seed: int = 42,
    gap_length_pool: np.ndarray | None = None,
    routing_k: int = 2,
    residual_space: bool = True,
    **imputer_kw,
) -> dict:
    """
    End-to-end: window -> mask -> :func:`impute_all_methods` (routing
    features -> GMM -> every imputer) -> score.

    All five methods are fit and scored on the same routing-eligible
    patient set (whichever subset extract_routing_features could produce a
    valid GMM feature vector for) -- not just hard_cluster/soft_moe, which
    need it structurally. pooled, covariate_mice, and linear_interp don't
    themselves need routing, but restricting them to the same patients
    keeps the RMSE comparison apples-to-apples (matching n_patients and
    n_masked_cells across all five) rather than letting them silently
    score a larger, different pool.

    Parameters
    ----------
    covariates : DataFrame, optional
        Ready-made, all-numeric, indexed by PtID. Supply this when the
        demographics file is not Dataset 1's -- it bypasses
        `build_covariate_matrix` entirely, so `df_demo_life` and
        `df_sample_wide_numeric` can be omitted.
    demo_cols : sequence of str
        Which demographic columns `build_covariate_matrix` should take when
        `covariates` is not supplied.
    residual_space : bool
        When True (the default) every MICE-family method models the residual
        left after a covariate-conditioned structural surface, seeded by the
        two-anchor local BLUP, and hands back off to that seed wherever local
        evidence reaches -- see :mod:`src.residual_imputation`. Setting it
        False restores the raw-space behaviour these methods had before, for
        ablation.

    Returns
    -------
    dict: "window", "window_masked", "mask", "routing_features", "routing"
    (fit_gmm_routing's dict), "covariates", "results" (dict of the imputed
    DataFrames -- the five original methods, plus "residual_only" when
    residual_space is on), "residual_context" (None when it is off),
    "overall_rmse", "per_patient_rmse".
    """
    window = extract_patient_window(df_dia_dia, n_days=n_days)
    window_masked, mask = mask_observed_fraction(
        window, frac=mask_frac, scheme=mask_scheme, seed=seed, gap_length_pool=gap_length_pool
    )
    if covariates is None:
        # Built for every row and narrowed to the routing-eligible ones inside
        # impute_all_methods; build_covariate_matrix is a join plus reindex, so
        # this is the same frame it would build for the eligible rows directly.
        covariates = build_covariate_matrix(
            df_demo_life, df_sample_wide_numeric, window_masked.index, demo_cols)

    fitted = impute_all_methods(window_masked, covariates, seed=seed, routing_k=routing_k,
                                residual_space=residual_space, **imputer_kw)
    overall_df, per_patient_df = summarize_rmse(window, mask, fitted["results"])

    return {
        "window": window, "window_masked": window_masked, "mask": mask,
        **fitted,
        "overall_rmse": overall_df, "per_patient_rmse": per_patient_df,
    }


def impute_all_methods(
    window_masked: pd.DataFrame,
    covariates: pd.DataFrame,
    seed: int = 42,
    routing_k: int = 2,
    residual_space: bool = True,
    **imputer_kw,
) -> dict:
    """
    Every imputer of the comparison (TWI aside), on an already-masked window.

    The part of :func:`run_comparison` after masking, so that analyses which
    mask differently (the glucodensity and trial-contrast analyses) run the
    paper's methods exactly as the comparison does: leak-safe routing
    features from the masked window, one GMM for hard and soft routing, the
    shared residual context, and the eight methods -- all restricted to the
    routing-eligible rows.

    Returns
    -------
    dict: "routing_features", "routing", "covariates" (narrowed to the
    eligible rows), "results" (method -> imputed DataFrame over the eligible
    rows), "residual_context", "residual_contexts".
    """
    imputer_defaults = {"random_state": seed}
    imputer_defaults.update(imputer_kw)

    routing_features = extract_routing_features(window_masked)
    routing = fit_gmm_routing(routing_features, k=routing_k, random_state=seed)
    hard_labels, responsibilities = routing["hard_labels"], routing["responsibilities"]

    # All four methods operate on the SAME routing-eligible patient set, not
    # just hard_cluster/soft_moe -- otherwise pooled/covariate_mice's larger
    # patient pool (the ~11 patients dropped only because their masked
    # window wasn't DWT-decomposable) makes their n_patients/n_masked_cells
    # differ from the cluster-routed methods', which isn't a fair like-for-
    # like RMSE comparison even though each individual number is correct.
    window_masked_routed = window_masked.loc[hard_labels.index]
    covariates = covariates.reindex(window_masked_routed.index)
    cgm_cols = list(window_masked_routed.columns)

    # Every MICE-family method models the RESIDUAL by default: the structural
    # surface and the local seed are built once from the masked window and
    # shared, so the four methods still differ only in their routing
    # strategy, which is the question this comparison exists to ask.
    # residual_space=False restores the pre-existing raw-space behaviour and
    # is what the notebook's ablation switches off.
    context = None
    work = window_masked_routed
    seed_kw = {}
    if residual_space:
        context = prepare_residual_space(
            window_masked_routed, covariates, routing_features, seed=seed
        )
        work = context["residual"]
        seed_kw = {"seed": context["seed"]}

    def _finish(residual_out: pd.DataFrame) -> pd.DataFrame:
        """Hand off from local evidence to the model, then undo the transform."""
        if context is None:
            return residual_out
        return restore(combine_local_and_model(residual_out, context), context)

    pooled = _finish(impute_pooled(work, **seed_kw, **imputer_defaults))
    covariate_cond = _finish(impute_covariate_conditioned(
        work, covariates, cgm_cols, **seed_kw, **imputer_defaults))
    linear_interp = impute_linear_interp(window_masked_routed)

    cluster_fit = fit_cluster_imputers(work, hard_labels, **seed_kw, **imputer_defaults)
    candidates = get_cluster_candidates(work, cluster_fit)
    hard = _finish(combine_hard_cluster(candidates, hard_labels))
    soft = _finish(combine_soft_moe(candidates, responsibilities))

    results = {
        "pooled": pooled, "hard_cluster": hard, "soft_moe": soft,
        "covariate_mice": covariate_cond, "linear_interp": linear_interp,
    }
    residual_contexts = None
    if context is not None:
        results["residual_only"] = impute_residual_only(context)
        # The same routing question, asked of the residual pipeline itself
        # rather than of the chained equations layered on top of it.
        residual_contexts = fit_cluster_residual_contexts(
            window_masked_routed, covariates, routing_features, hard_labels, seed=seed
        )
        residual_candidates = get_residual_candidates(residual_contexts)
        results["residual_hard_cluster"] = combine_hard_cluster(
            residual_candidates, hard_labels)
        results["residual_soft_moe"] = combine_soft_moe(
            residual_candidates, responsibilities)

    return {
        "routing_features": routing_features, "routing": routing,
        "covariates": covariates, "results": results,
        "residual_context": context, "residual_contexts": residual_contexts,
    }


# ---------------------------------------------------------------------------
# RMSE stratified by the length of the gap each cell sits in
# ---------------------------------------------------------------------------

def masked_run_length_map(mask: pd.DataFrame) -> pd.DataFrame:
    """
    Label every masked cell with the length of the run it belongs to.

    A pooled RMSE weights cells equally, so it is dominated by whichever
    gap length happens to supply the most cells -- and under either masking
    scheme that is the short gaps. Two methods with identical pooled RMSE
    can behave completely differently at the lengths that actually matter,
    and the pooled number cannot tell them apart. Attaching a run length to
    each cell is what makes the breakdown possible.

    Runs are measured on the artificial mask alone. A masked run that
    happens to abut a pre-existing real gap is *not* merged with it: the
    scored quantity is the artificial removal, and its neighbours on the
    real side were already absent from the input for every method equally.

    Returns
    -------
    DataFrame of ints, same shape/index/columns as mask: the containing
    run's length at each masked cell, 0 at unmasked cells.
    """
    m = mask.to_numpy()
    out = np.zeros(m.shape, dtype=int)
    for i, row in enumerate(m):
        if not row.any():
            continue
        change = np.flatnonzero(np.diff(row)) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [row.size]))
        for s, e in zip(starts, ends):
            if row[s]:
                out[i, s:e] = e - s
    return pd.DataFrame(out, index=mask.index, columns=mask.columns)


def rmse_by_gap_length(
    window_true: pd.DataFrame,
    mask: pd.DataFrame,
    results: dict,
    minutes_per_step: float = 5.0,
    bands=None,
) -> dict:
    """
    Held-out RMSE per method, broken down by masked-gap duration.

    Each masked cell is assigned to a duration band by the length of the
    contiguous masked run containing it (:func:`masked_run_length_map`),
    then RMSE is computed within each band. The "overall" column pools
    every scoreable cell and reproduces :func:`masked_rmse` exactly, so the
    breakdown and the headline number are guaranteed to be the same
    quantity cut two ways rather than two independent computations that
    might drift apart.

    Cells whose prediction is NaN are excluded band-by-band on the same
    rule :func:`masked_rmse` uses, so a method missing predictions in one
    band still reports honestly in the others.

    Parameters
    ----------
    window_true : DataFrame
        Ground-truth window (the unmasked values).
    mask : DataFrame
        Boolean, True at artificially removed cells.
    results : dict
        method name -> imputed DataFrame, as in :func:`summarize_rmse`.
    minutes_per_step : float
        Sampling interval, used to convert run lengths into the duration
        bands. 5.0 for 288-reading days.
    bands : list of (upper_minutes, label), optional
        Defaults to :data:`~src.feature_engineering.GAP_BANDS`, so this
        table and Section 1's gap-distribution chart use the same bins and
        can be read against each other.

    Returns
    -------
    dict with:
        "rmse"     : DataFrame, method x (bands..., "overall").
        "n_scored" : DataFrame, same shape -- cells behind each figure.
        "cells"    : Series, scoreable cells per band pooled over methods'
                     shared mask (the exposure the table is built on).
    A band no method has any cell in is dropped from all three, so the
    table never carries all-NaN columns for durations this mask never
    produced.
    """
    if bands is None:
        bands = GAP_BANDS

    run_len = masked_run_length_map(mask)
    labels = [label for _, label in bands]

    rmse_rows, n_rows = {}, {}
    for name, imputed in results.items():
        common = window_true.index.intersection(imputed.index)
        true = window_true.loc[common]
        pred = imputed.loc[common, true.columns]
        rl = run_len.loc[common, true.columns].to_numpy()
        minutes = rl * minutes_per_step

        scoreable = mask.loc[common, true.columns].to_numpy() & ~pred.isna().to_numpy()
        diff2 = (true.to_numpy() - pred.to_numpy()) ** 2

        row_rmse, row_n, lower = {}, {}, 0.0
        for upper, label in bands:
            sel = scoreable & (minutes > lower) & (minutes <= upper)
            row_rmse[label] = float(np.sqrt(diff2[sel].mean())) if sel.any() else np.nan
            row_n[label] = int(sel.sum())
            lower = upper
        row_rmse["overall"] = (
            float(np.sqrt(diff2[scoreable].mean())) if scoreable.any() else np.nan
        )
        row_n["overall"] = int(scoreable.sum())
        rmse_rows[name], n_rows[name] = row_rmse, row_n

    cols = labels + ["overall"]
    rmse_df = pd.DataFrame(rmse_rows).T[cols]
    n_df = pd.DataFrame(n_rows).T[cols]

    empty = [c for c in labels if (n_df[c] == 0).all()]
    if empty:
        rmse_df = rmse_df.drop(columns=empty)
        n_df = n_df.drop(columns=empty)

    return {
        "rmse": rmse_df,
        "n_scored": n_df,
        "cells": n_df.drop(columns="overall").max(axis=0),
    }


def plot_rmse_by_gap_length(stratified: dict, scheme_name: str = "", ax=None,
                            methods=None):
    """
    RMSE against gap duration, one line per method.

    Read the *ordering* per band, not just the slopes. Every method gets
    worse as the gap widens -- that much is mechanical -- but they diverge
    at different rates, and whether the ranking is stable across bands is
    the thing a pooled RMSE cannot show. A method that wins overall while
    losing badly in one band is a different proposition from one that wins
    everywhere.

    Series carry a distinct marker and linestyle as well as a colour,
    because methods can land on numerically identical curves (an imputer
    falling back to interpolation, say) and a purely colour-coded line
    would then be invisible underneath its neighbour rather than visibly
    coincident with it.

    `methods` selects and orders which rows to draw. The palette holds
    eight hues and they are never cycled -- a ninth series would repeat a
    colour and make two methods look like one -- so past eight this raises
    and asks for a subset instead of quietly producing a misleading figure.
    The full table is always the complete record; the chart is a reading of
    it.
    """
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
    rmse = stratified["rmse"].drop(columns="overall")
    if methods is not None:
        missing = [m for m in methods if m not in rmse.index]
        if missing:
            raise KeyError(f"not in the stratified table: {missing}")
        rmse = rmse.loc[list(methods)]
    if len(rmse) > len(palette):
        raise ValueError(
            f"{len(rmse)} methods but {len(palette)} palette slots, and hues are "
            f"not cycled. Pass methods=[...] to choose which to draw "
            f"(available: {list(rmse.index)})."
        )

    if ax is None:
        _, ax = plt.subplots(figsize=(9.5, 4.8))

    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    styles = ["-", "--", "-.", ":"]

    x = np.arange(rmse.shape[1])
    for i, method in enumerate(rmse.index):
        ax.plot(x, rmse.loc[method].to_numpy(),
                marker=markers[i % len(markers)], ms=6, lw=2,
                ls=styles[i % len(styles)], mfc="none", mew=1.6,
                color=palette[i % len(palette)], label=method, zorder=3 + i)

    ax.set_xticks(x)
    ax.set_xticklabels(rmse.columns, color="#52514e")
    ax.set_xlabel("length of the masked gap", color="#52514e", labelpad=8)
    ax.set_ylabel("RMSE (mg/dL)", color="#52514e", labelpad=8)
    ax.set_title("Imputation error grows with gap length -- at different rates per method",
                 color="#0b0b0b", fontsize=11.5, loc="left",
                 pad=26 if scheme_name else 12)
    if scheme_name:
        ax.text(0, 1.02, scheme_name, transform=ax.transAxes,
                color="#52514e", fontsize=9.5, va="bottom")

    ax.yaxis.grid(True, color="#e6e6e3", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d6d6d2")
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(frameon=False, fontsize=9, ncols=min(4, len(rmse.index)),
              loc="upper left")
    ax.margins(y=0.18)
    return ax
