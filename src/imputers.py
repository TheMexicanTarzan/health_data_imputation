"""Masking protocols and imputers.

Code name -> name in the paper:
    linear_interp          Interpolation
    twi                    TWI
    residual_only          PR
    residual_hard_cluster  PR-h
    residual_soft_moe      PR-s
    pooled                 PR+CE
    hard_cluster           PR+CE-h
    soft_moe               PR+CE-s
    covariate_mice         PR+CE-x
    observed_only          Unfilled
    ou_bridge              Sampled PR
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src.clustering import _prepare_matrix
from src.features import concatenate_days, segmented_dwt, segmented_energy_contributions
from src.residual import (combine_local_and_model, make_imputer, prepare_residual_space,
                          restore)


def extract_patient_window(
    df_dia_dia: pd.DataFrame,
    n_days: int = 7,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
    min_observed: int = 1,
) -> pd.DataFrame:
    """Each participant's first n_days recorded days, concatenated."""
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
    """Remove a fraction of the observed cells, independently or as contiguous runs."""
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
    """Pool of the cohort's real dropout-episode lengths."""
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


def extract_routing_features(
    window_masked: pd.DataFrame,
    wavelet: str = "haar",
    level: int = 8,
    max_gap: int = 10,
) -> pd.DataFrame:
    """Routing features from the masked window only."""
    dwt = segmented_dwt(window_masked, wavelet=wavelet, level=level, max_gap=max_gap)
    X = segmented_energy_contributions(dwt, log=True)
    usable = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    dropped = X.index[~usable].tolist()
    if dropped:
        print(f"Dropped {len(dropped)} patient(s) with no decomposable segment "
              f"(or only a perfectly flat one) in their masked window: {dropped}")
    return X[usable]


def fit_gmm_routing(routing_features: pd.DataFrame, k: int = 2, random_state: int = 42) -> dict:
    """One Gaussian mixture giving hard labels and responsibilities."""
    Xs, index = _prepare_matrix(routing_features)
    gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=random_state)
    gmm.fit(Xs)
    hard_labels = pd.Series(gmm.predict(Xs), index=index, name="cluster")
    responsibilities = pd.DataFrame(
        gmm.predict_proba(Xs), index=index, columns=[f"resp_{c}" for c in range(k)]
    )
    return {"hard_labels": hard_labels, "responsibilities": responsibilities, "gmm": gmm}


DEFAULT_DEMO_COLS = ("Gender", "T1DDiagAge", "DaysWkEx")


def build_covariate_matrix(
    df_demo_life: pd.DataFrame,
    df_sample_wide_numeric: pd.DataFrame,
    patient_index,
    demo_cols=DEFAULT_DEMO_COLS,
) -> pd.DataFrame:
    """Demographic columns plus every lab analyte, reindexed onto patient_index."""
    demo_cols = list(demo_cols)
    demo = df_demo_life.set_index("PtID")[demo_cols]
    if "Gender" in demo.columns and not pd.api.types.is_numeric_dtype(demo["Gender"]):
        demo = demo.assign(Gender=(demo["Gender"] == "M").astype(float))
    covariates = demo.join(df_sample_wide_numeric, how="left")
    return covariates.reindex(patient_index)


def _fit_transform_iterative(
    matrix: pd.DataFrame, max_iter: int = 5, n_nearest_features: int | None = 10,
    initial_strategy: str = "mean", random_state: int = 42,
    seed: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Chained equations that leave all-missing columns missing."""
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
    """Chained equations on the CGM columns."""
    return _fit_transform_iterative(window_masked, **kw)


def impute_residual_only(context: dict) -> pd.DataFrame:
    """PR without chained equations."""
    return restore(context["seed"], context)


def fit_cluster_residual_contexts(
    window_masked: pd.DataFrame,
    covariates: pd.DataFrame | None,
    dynamics: pd.DataFrame | None,
    hard_labels: pd.Series,
    **kw,
) -> dict:
    """One residual context per cluster."""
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
    """Every participant's PR prediction under every cluster's context."""
    return {k: restore(ctx["seed"], ctx) for k, ctx in contexts.items()}


def impute_covariate_conditioned(
    window_masked: pd.DataFrame, covariates: pd.DataFrame, cgm_cols, **kw
) -> pd.DataFrame:
    """Chained equations on the CGM columns and the covariates."""
    covariates = covariates.reindex(window_masked.index)
    augmented = pd.concat([window_masked, covariates], axis=1)
    seed = kw.pop("seed", None)
    if seed is not None:
        seed = pd.concat([seed.reindex(window_masked.index), covariates], axis=1)
    imputed = _fit_transform_iterative(augmented, seed=seed, **kw)
    return imputed[cgm_cols]


def impute_linear_interp(window_masked: pd.DataFrame) -> pd.DataFrame:
    """Linear interpolation, flat beyond the first and last reading."""
    result = window_masked.copy()
    x_full = np.arange(window_masked.shape[1])
    for pid, row in window_masked.iterrows():
        y = row.to_numpy(dtype=float)
        valid = ~np.isnan(y)
        if not valid.any():
            continue
        result.loc[pid] = np.interp(x_full, x_full[valid], y[valid])
    return result


def _twi_single_curve_quiet(y: np.ndarray, **kw) -> tuple[np.ndarray, bool]:
    """TWI with solver warnings returned instead of printed."""
    import warnings
    from src.twi import _twi_single_curve

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        filled = _twi_single_curve(y, **kw)
    return filled, len(caught) > 0


def fit_cluster_imputers(
    window_masked: pd.DataFrame, hard_labels: pd.Series,
    max_iter: int = 5, n_nearest_features: int | None = 10,
    initial_strategy: str = "mean", random_state: int = 42,
    seed: pd.DataFrame | None = None,
) -> dict:
    """One chained-equations imputer per cluster."""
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
    """Every participant transformed by every cluster imputer."""
    imputers = cluster_fit_result["imputers"]
    usable = cluster_fit_result["usable_columns"]
    seed = cluster_fit_result.get("seed")
    candidates = {}
    for k, imputer in imputers.items():
        imputer.seed_ = (None if seed is None else
                         seed.reindex(index=window_masked.index,
                                      columns=usable).to_numpy(dtype=float))
        imputed_usable = imputer.transform(window_masked[usable])
        result = pd.DataFrame(np.nan, index=window_masked.index, columns=window_masked.columns)
        result[usable] = imputed_usable
        candidates[k] = result
    return candidates


def combine_hard_cluster(candidates: dict, hard_labels: pd.Series) -> pd.DataFrame:
    """Each participant's row from their own cluster's candidate."""
    any_candidate = next(iter(candidates.values()))
    result = pd.DataFrame(index=any_candidate.index, columns=any_candidate.columns, dtype=float)
    for k, candidate in candidates.items():
        members = hard_labels.index[hard_labels == k].intersection(result.index)
        result.loc[members] = candidate.loc[members]
    return result


def combine_soft_moe(candidates: dict, responsibilities: pd.DataFrame) -> pd.DataFrame:
    """Responsibility-weighted average of the cluster candidates."""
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


def masked_rmse(window_true: pd.DataFrame, imputed: pd.DataFrame, mask: pd.DataFrame) -> tuple[float, pd.Series]:
    """RMSE at the masked cells."""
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
    """Overall and per-participant RMSE for every method."""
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
    """Window, mask, impute and score."""
    window = extract_patient_window(df_dia_dia, n_days=n_days)
    window_masked, mask = mask_observed_fraction(
        window, frac=mask_frac, scheme=mask_scheme, seed=seed, gap_length_pool=gap_length_pool
    )
    if covariates is None:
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
    """Every imputer except TWI on a masked window."""
    imputer_defaults = {"random_state": seed}
    imputer_defaults.update(imputer_kw)

    routing_features = extract_routing_features(window_masked)
    routing = fit_gmm_routing(routing_features, k=routing_k, random_state=seed)
    hard_labels, responsibilities = routing["hard_labels"], routing["responsibilities"]

    window_masked_routed = window_masked.loc[hard_labels.index]
    covariates = covariates.reindex(window_masked_routed.index)
    cgm_cols = list(window_masked_routed.columns)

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
        """Combine local and model predictions, then restore the scale."""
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


def masked_run_length_map(mask: pd.DataFrame) -> pd.DataFrame:
    """Length of the masked run containing each masked cell."""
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
