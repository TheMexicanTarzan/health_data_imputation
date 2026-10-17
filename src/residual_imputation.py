r"""
Residual-space imputation: a covariate-conditioned structural surface, a
donor-based initial fill, and MICE run on what is left over.

Every MICE-family method in :mod:`src.cgm_imputation_comparison` routes
through here by default. The engine is unchanged (sklearn's
IterativeImputer); what changes is *what it is asked to model*.

Motivation
----------
Section 7's comparison put every cross-patient method below a per-patient
linear interpolation, and `covariate_mice` on top of `pooled`. Both follow
from the same cause: with patients as rows and 2016 time-steps as columns,
`IterativeImputer` sees an unordered cross-sectional table. It cannot use
temporal continuity, and with `n_nearest_features=10` drawn from 2023
columns by absolute correlation, a covariate reaches a given column's
regression a few percent of the time. Appending covariates to that matrix
cannot help much because there is nowhere for a patient-level quantity to
act.

This module gives them somewhere to act, by splitting each trace into

    y(i, t) = mu(i) + d_i(tau(t))  +  sigma(i) * r(i, t)
              \________________/     \_______________/
               structural surface     residual, handed to MICE

with tau(t) the clock slot. mu and sigma are patient-level scalars that
Section 3 showed are covariate-predictable (R-squared 0.41 and 0.34 from
HBA1C alone); d_i is the patient's own diurnal profile. The surface is
subtracted before imputation and added back after, so covariates touch
every imputed cell through two or three well-estimated parameters instead
of 2016 slope coefficients -- and nothing MICE does can damage it.

The alignment result this is built on
-------------------------------------
`check_alignment` measures whether clock slot *j* means the same wall-clock
time for every patient. On this cohort it does not, and the failure is
specific:

- Across patients, mean pairwise profile correlation is 0.10 as stored and
  0.60 after an optimal circular shift -- the *shapes* agree, the phases do
  not. 74% of patient pairs need more than a 2-hour shift.
- Within a patient, odd days against even days correlate 0.42 at lag 0,
  with the best lag at a median of -1 slot. A patient's own days are
  mutually registered.
- Registering patients to a common template helps, but far less than the
  in-sample numbers suggest: fitting lags on odd days and scoring on even
  days moves cross-patient correlation from 0.05 to 0.13, against an
  in-sample 0.41. Lags reproduce across halves within an hour for only 34%
  of patients, and for the flattest quartile registration makes agreement
  *worse* (0.031 -> 0.013).

Three consequences, all of them load-bearing here:

1. **No cohort-pooled quantity may be indexed by clock slot** unless it has
   been registered first, and even then it is weak. The diurnal profile is
   therefore estimated **per patient from their own days**, which need no
   registration and are three times more informative (0.42 against 0.13).
2. **The registered cohort template survives only as a fallback** for slots
   a patient never observed, entering through a small pseudo-count and only
   for patients whose own rhythm is strong enough to register confidently.
3. **Cross-patient donors must be matched on something phase-invariant.**
   Value-wise distance on stored column index is meaningless here. The
   distance used is Euclidean in `rc_log` space -- wavelet energy *shares*,
   which are level-invariant by construction (rows sum to 1 before the
   logit) and approximately shift-invariant, and which the notebook already
   computes leak-safely from the masked window.

Unit of analysis, split by role
-------------------------------
- **Day-curves** (n_patients x n_days x 288, registered within patient for
  free) are the unit for the diurnal profile, for donor matching, and for
  the residual fill. A patient's own other days at the same clock slot are
  the single best donor class available, and the concatenated layout hides
  them by folding them into one row.
- **The concatenated per-patient record** is the unit for the dynamics
  descriptor and the patient-level scalars. `rc_log` needs the long span --
  288 points barely supports an 8-level DWT and cannot see anything slower
  than a day -- and mu/sigma are patient-level by definition.

What the donors contribute, and what they do not
------------------------------------------------
The three candidate sources of neighbour information are deliberately used
once each, so nothing is double-counted:

- **Covariates** are spent on the surface (mu, sigma) and do not enter the
  donor distance. Re-adding them there would re-inject the level dimension
  the residual transform just removed.
- **Distributional properties** (level, spread) are what the surface
  already encodes, so they are not the payload either.
- **The curves themselves** are the payload -- donors contribute their
  standardized residuals at the same clock slot, never their raw values,
  so no donor's level or scale can leak into the target patient.
"""

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


# ---------------------------------------------------------------------------
# Reshaping: 2016 concatenated columns <-> (patient, day, clock slot)
# ---------------------------------------------------------------------------

def to_day_cube(window: pd.DataFrame, n_slots: int = 288) -> np.ndarray:
    """
    (n_patients, n_days, n_slots) view of a concatenated-day window.

    `extract_patient_window` lays 7 day-rows end to end into 2016 columns,
    so column t is day t // 288 at clock slot t % 288. Every operation in
    this module that touches time-of-day works on the cube; everything that
    treats the trace as one signal works on the flat frame.
    """
    n_patients, n_cols = window.shape
    if n_cols % n_slots:
        raise ValueError(
            f"window has {n_cols} columns, not a whole number of {n_slots}-slot "
            f"days -- to_day_cube cannot infer the day boundaries."
        )
    return window.to_numpy(dtype=float).reshape(n_patients, n_cols // n_slots, n_slots)


def day_cube_from_long(df_dia_dia: pd.DataFrame, id_col: str = "PtID",
                       day_col: str = "dia", value_prefix: str = "CGM_") -> tuple:
    """
    (n_patients, max_days, n_slots) cube straight from the one-row-per-day file.

    `to_day_cube` needs a rectangular window; this builds the cube from the
    raw table instead, NaN-padding each patient out to the cohort's longest
    record. Used for :func:`check_alignment`, which wants every day a patient
    has rather than the seven the imputation window keeps -- the alignment
    question is a property of the data, and the test is much better powered
    with a median of fifteen days per patient than with seven.

    Returns
    -------
    (cube, patient_index)
    """
    value_cols = sorted(
        (c for c in df_dia_dia.columns if c.startswith(value_prefix)),
        key=lambda c: int(c[len(value_prefix):]),
    )
    n_slots = len(value_cols)
    groups = list(df_dia_dia.sort_values([id_col, day_col]).groupby(id_col, sort=True))
    max_days = max(len(g) for _, g in groups)
    cube = np.full((len(groups), max_days, n_slots), np.nan)
    for i, (_, g) in enumerate(groups):
        block = g[value_cols].to_numpy(dtype=float)
        cube[i, :len(block)] = block
    return cube, pd.Index([pid for pid, _ in groups], name=id_col)


def from_day_cube(cube: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    """Inverse of :func:`to_day_cube`, restoring `like`'s index and columns."""
    return pd.DataFrame(cube.reshape(cube.shape[0], -1), index=like.index, columns=like.columns)


# ---------------------------------------------------------------------------
# The alignment diagnostic the rest of the module is conditioned on
# ---------------------------------------------------------------------------

def _as_fit_mask(fit_index, index) -> np.ndarray:
    """
    Normalize a `fit_index` into a boolean row mask over `index`.

    None means "every row", which is what makes fit_index a no-op by
    default -- the pooled estimates then come from the whole cohort exactly
    as they did before this parameter existed.
    """
    if fit_index is None:
        return np.ones(len(index), dtype=bool)
    return pd.Index(index).isin(pd.Index(fit_index)).astype(bool)


def _nan_profile(block: np.ndarray, min_slots: int) -> np.ndarray | None:
    """Centred mean profile over the day-axis, or None if too sparse."""
    if block.size == 0:
        return None
    with np.errstate(invalid="ignore"):
        v = np.nanmean(block, axis=0)
    if np.isfinite(v).sum() < min_slots:
        return None
    v = np.nan_to_num(v - np.nanmean(v), nan=0.0)
    return v if v.std() > 1e-9 else None


def _circular_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Circular cross-correlation of two z-scored profiles, all lags."""
    n = a.size
    return np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n=n) / n


def check_alignment(cube: np.ndarray, min_slots: int = 240, min_days: int = 6,
                    max_pairs_patients: int = 70, seed: int = 0) -> dict:
    """
    Does clock slot *j* mean the same wall-clock time for every patient?

    Three numbers decide it, and the third is the one that matters:

    - `pooled_amplitude` against `mean_individual_amplitude`. Individual
      rhythms that cancel when averaged are the signature of misalignment,
      but a low ratio alone cannot separate "misaligned" from "genuinely
      different rhythms".
    - `cross_lag0` against `cross_bestlag`. If shapes agree only after a
      shift, the difference is phase rather than rhythm.
    - `within_lag0` against `within_bestlag`, from odd days against even
      days of the *same* patient. This is the control that makes the second
      comparison readable: maximizing correlation over 288 candidate lags
      inflates it even for genuinely aligned profiles, and this measures by
      how much at the cohort's actual noise level. It also reports whether
      a patient's own days share one phase, which decides whether they can
      serve as donors without registration.

    Returns
    -------
    dict of scalars, plus "verdict" -- "aligned", "misaligned", or
    "partial". Nothing else in this module reads the verdict; it is for the
    analyst, who has to decide whether the diurnal machinery is worth
    keeping at all.
    """
    n_patients, n_days, n_slots = cube.shape

    # -- individual and pooled profiles -------------------------------------
    profiles, amps = [], []
    for i in range(n_patients):
        v = _nan_profile(cube[i], min_slots)
        if v is None:
            continue
        profiles.append(v)
        amps.append(v.max() - v.min())
    if len(profiles) < 3:
        return {"verdict": "undetermined", "n_usable": len(profiles)}
    P = np.asarray(profiles)
    pooled = P.mean(0)
    Z = P / (P.std(1, keepdims=True) + 1e-9)

    # -- within-patient control: odd days vs even days ----------------------
    within = []
    for i in range(n_patients):
        if n_days < min_days:
            break
        a = _nan_profile(cube[i, 0::2], min_slots)
        b = _nan_profile(cube[i, 1::2], min_slots)
        if a is None or b is None:
            continue
        cc = _circular_xcorr(a / a.std(), b / b.std())
        k = int(np.argmax(cc))
        within.append((cc[0], cc[k], k if k <= n_slots // 2 else k - n_slots))
    within = np.asarray(within) if within else np.empty((0, 3))

    # -- cross-patient pairs -------------------------------------------------
    rng = np.random.default_rng(seed)
    take = min(max_pairs_patients, len(Z))
    sel = rng.choice(len(Z), size=take, replace=False) if len(Z) > take else np.arange(len(Z))
    cross = []
    for a in range(take):
        for b in range(a + 1, take):
            cc = _circular_xcorr(Z[sel[a]], Z[sel[b]])
            k = int(np.argmax(cc))
            cross.append((cc[0], cc[k], k if k <= n_slots // 2 else k - n_slots))
    cross = np.asarray(cross)

    inflation = (within[:, 1] - within[:, 0]).mean() if len(within) else np.nan
    out = {
        "n_usable": len(P),
        "pooled_amplitude": float(pooled.max() - pooled.min()),
        "mean_individual_amplitude": float(np.mean(amps)),
        "amplitude_ratio": float((pooled.max() - pooled.min()) / np.mean(amps)),
        "within_lag0": float(within[:, 0].mean()) if len(within) else np.nan,
        "within_bestlag": float(within[:, 1].mean()) if len(within) else np.nan,
        "within_lag_inflation": float(inflation),
        "within_phase_stable_frac": (float((np.abs(within[:, 2]) <= 6).mean())
                                     if len(within) else np.nan),
        "cross_lag0": float(cross[:, 0].mean()),
        "cross_bestlag": float(cross[:, 1].mean()),
        "cross_lag_gain": float((cross[:, 1] - cross[:, 0]).mean()),
        "cross_phase_aligned_frac": float((np.abs(cross[:, 2]) <= 6).mean()),
    }
    # A gain well beyond the within-patient inflation baseline is phase, not
    # the lag search flattering itself.
    if np.isfinite(inflation) and out["cross_lag_gain"] > 2 * inflation:
        out["verdict"] = "misaligned"
    elif out["cross_phase_aligned_frac"] > 0.5:
        out["verdict"] = "aligned"
    else:
        out["verdict"] = "partial"
    return out


def plot_alignment(cube, min_slots: int = 240, n_show: int = 25, ax=None):
    """
    The alignment result in three panels, in the order the argument runs.

    Left: the cohort profile as stored, against the same profiles after
    registration. If clock slots were comparable across patients the two
    would coincide; a pooled profile that grows when the curves are shifted
    is rhythm that was cancelling.

    Middle: individual profiles, which is where the shapes being similar but
    out of phase is visible directly.

    Right: the distribution of the shift each patient needs. Concentrated at
    zero means aligned; spread across the day means the stored index is not a
    clock.
    """
    import matplotlib.pyplot as plt

    n_slots = cube.shape[2]
    profiles = []
    for i in range(cube.shape[0]):
        v = _nan_profile(cube[i], min_slots)
        if v is not None:
            profiles.append(v)
    P = np.asarray(profiles)
    reg = register_profiles(cube, min_slots=min_slots)

    keep = np.array([_nan_profile(cube[i], min_slots) is not None
                     for i in range(cube.shape[0])])
    lags = reg["lags"][keep]
    Pr = np.array([np.roll(P[i], -lags[i]) for i in range(len(P))])

    if ax is None:
        _, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    hours = np.arange(n_slots) / (n_slots / 24)

    ax[0].plot(hours, P.mean(0), lw=2, label=f"as stored (amp {np.ptp(P.mean(0)):.0f})")
    ax[0].plot(hours, Pr.mean(0), lw=2, label=f"registered (amp {np.ptp(Pr.mean(0)):.0f})")
    ax[0].axhline(0, color="0.7", lw=0.8)
    ax[0].set_title("cohort mean profile")
    ax[0].set_xlabel("stored slot index, in hours")
    ax[0].set_ylabel("mg/dL from patient mean")
    ax[0].legend(fontsize=8)

    for v in P[:n_show]:
        ax[1].plot(hours, v, lw=0.7, alpha=0.6)
    ax[1].set_title(f"{min(n_show, len(P))} individual profiles")
    ax[1].set_xlabel("stored slot index, in hours")

    ax[2].hist(lags / (n_slots / 24), bins=24, range=(0, 24))
    ax[2].set_title("shift needed to register")
    ax[2].set_xlabel("hours")
    return ax


# ---------------------------------------------------------------------------
# Registration -- deliberately weak, see the module docstring
# ---------------------------------------------------------------------------

def register_profiles(cube: np.ndarray, min_slots: int = 240, n_iter: int = 8,
                      amp_quantile: float = 0.25,
                      fit_mask: np.ndarray | None = None) -> dict:
    """
    Per-patient circular lag onto a shared template, for patients that can
    carry one.

    Procrustes-style: shift every profile onto the current template, average
    the shifted profiles into a new template, repeat. The template is what
    a cohort diurnal profile *should* have been if the recordings had begun
    at the same clock time.

    **Gated on purpose.** Held-out testing (lags fitted on odd days, scored
    on even) showed the flattest quartile of patients getting *worse*
    agreement after registration -- a profile with no rhythm has no phase,
    so the fitted lag is noise and applying it injects a rhythm the patient
    does not have. Patients below `amp_quantile` of the cohort's own
    peak-to-trough distribution are therefore left at lag 0 and marked
    unregistered, and callers should give the template no weight for them.

    `fit_mask` restricts which patients *build* the template without
    restricting who gets registered onto it -- the cluster-routed residual
    methods need a template estimated from one cluster and applied to
    everyone. When it is None the template-building and registered sets
    coincide, which is the original single-cohort behaviour.

    Returns
    -------
    dict: "lags" (int array, one per patient row, 0 where not registered),
    "registered" (bool array), "template" (n_slots array, mg/dL, centred).
    """
    n_patients, _, n_slots = cube.shape
    profiles = np.full((n_patients, n_slots), np.nan)
    for i in range(n_patients):
        v = _nan_profile(cube[i], min_slots)
        if v is not None:
            profiles[i] = v

    usable = np.isfinite(profiles).all(axis=1)
    lags = np.zeros(n_patients, dtype=int)
    registered = np.zeros(n_patients, dtype=bool)
    if usable.sum() < 3:
        return {"lags": lags, "registered": registered, "template": np.zeros(n_slots)}

    amps = profiles[usable].max(1) - profiles[usable].min(1)
    strong = amps >= np.quantile(amps, amp_quantile)
    idx = np.flatnonzero(usable)[strong]
    if idx.size < 3:
        return {"lags": lags, "registered": registered, "template": np.zeros(n_slots)}

    template_idx = idx if fit_mask is None else idx[fit_mask[idx]]
    if template_idx.size < 3:
        return {"lags": lags, "registered": registered, "template": np.zeros(n_slots)}

    Z = profiles[template_idx] / (profiles[template_idx].std(1, keepdims=True) + 1e-9)
    template = Z.mean(0)
    current = np.zeros(len(template_idx), dtype=int)
    for _ in range(n_iter):
        cc = np.fft.irfft(np.fft.rfft(Z, axis=1) * np.conj(np.fft.rfft(template)),
                          n=n_slots, axis=1) / n_slots
        new = cc.argmax(1)
        shifted = np.array([np.roll(Z[i], -new[i]) for i in range(len(template_idx))])
        if np.array_equal(new, current):
            break
        current, template = new, shifted.mean(0)

    if fit_mask is None:
        # Untouched original path: the patients that built the template are
        # exactly the ones registered onto it, and their lags are the ones
        # the loop converged on.
        lags[idx] = current
    else:
        # Template came from a subset; align every eligible patient onto the
        # finished template with the same correlation convention the loop
        # uses, so members and non-members are registered identically.
        Zall = profiles[idx] / (profiles[idx].std(1, keepdims=True) + 1e-9)
        cc = np.fft.irfft(np.fft.rfft(Zall, axis=1) * np.conj(np.fft.rfft(template)),
                          n=n_slots, axis=1) / n_slots
        lags[idx] = cc.argmax(1)
    registered[idx] = True
    # Return the template in mg/dL rather than z-units, so it can be blended
    # directly with a patient's own profile without a second rescaling.
    scale = np.median(profiles[template_idx].std(1))
    return {"lags": lags, "registered": registered, "template": template * scale}


# ---------------------------------------------------------------------------
# The structural surface
# ---------------------------------------------------------------------------

def _cross_fitted_linear(y: np.ndarray, X: np.ndarray, weights: np.ndarray,
                         n_folds: int = 5, seed: int = 0,
                         fit_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """
    Out-of-fold predictions of y from X, and the residual variance.

    Cross-fitted rather than in-sample because y here is derived from the
    same patient the prediction is later applied to: an in-sample fit would
    let a patient's own trace inform "what a patient like this looks like",
    which is exactly the leak the shrinkage exists to avoid. It also keeps
    the residual variance honest, and that variance *is* the shrinkage
    weight -- underestimating it would pull every patient toward the
    covariate prediction harder than the evidence supports.

    Weighted least squares: patients with sparse records have noisy y and
    should not drag the slope toward zero.

    `fit_mask` restricts which rows the slope is estimated from while still
    predicting every row, so one cluster's covariate model can be applied to
    the whole cohort. None means every row, the original behaviour.
    """
    n = len(y)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1) & np.isfinite(weights)
    fit_ok = ok if fit_mask is None else (ok & fit_mask)
    pred = np.full(n, np.nan)
    if fit_ok.sum() < 3 * X.shape[1] + 5:
        # Too few rows to estimate a slope per covariate: predict the
        # unconditional mean of the fit rows, the same fallback used below for
        # a fold that cannot be fitted. Returning NaN predictions here with a
        # finite variance used to slip past build_surface's own fallback (it
        # checks the variance only), leaving the whole surface NaN -- which
        # happens to a routed expert built on a small cluster.
        if fit_ok.sum() < 2:
            return pred, np.nan
        pred[np.isfinite(y)] = np.nanmean(y[fit_ok])
        return pred, float(np.nanvar(y[fit_ok], ddof=1))

    Xd = np.c_[np.ones(n), X]
    rng = np.random.default_rng(seed)
    fold = rng.permutation(np.arange(n) % n_folds)
    for f in range(n_folds):
        tr = fit_ok & (fold != f)
        te = ok & (fold == f)
        if tr.sum() < X.shape[1] + 2 or not te.any():
            continue
        sw = np.sqrt(np.clip(weights[tr], 1e-9, None))
        beta, *_ = np.linalg.lstsq(Xd[tr] * sw[:, None], y[tr] * sw, rcond=None)
        pred[te] = Xd[te] @ beta
    # Residual variance is the expert's own fit quality, so it is measured on
    # the rows the expert was fitted from, not on rows it merely predicts.
    both = np.isfinite(pred) & fit_ok
    resid_var = float(np.var(y[both] - pred[both], ddof=1)) if both.sum() > 2 else np.nan
    # Fall back to the unconditional mean where a fold could not be fitted.
    pred[~np.isfinite(pred) & np.isfinite(y)] = np.nanmean(y[fit_ok])
    return pred, resid_var


def _prepare_covariates(covariates: pd.DataFrame | None, index) -> np.ndarray:
    """Median-imputed, standardized, constant columns dropped."""
    if covariates is None or covariates.shape[1] == 0:
        return np.empty((len(index), 0))
    C = covariates.reindex(index).apply(pd.to_numeric, errors="coerce")
    C = C.fillna(C.median())
    C = C.loc[:, C.std() > 1e-9]
    if C.shape[1] == 0:
        return np.empty((len(index), 0))
    return ((C - C.mean()) / C.std()).to_numpy(dtype=float)


def build_surface(window_masked: pd.DataFrame, covariates: pd.DataFrame | None = None,
                  n_slots: int = 288, profile_smooth: int = 12,
                  min_slots: int = 200, seed: int = 0,
                  fit_index=None) -> dict:
    """
    The covariate-conditioned structural surface, from masked data only.

    Four quantities per patient, in the order they depend on each other:

    1. **`mu_own`, the slot-balanced own level.** The mean of the per-slot
       means, not the mean of the observed cells. Under gap-realistic
       masking a patient can lose a whole night, and a raw observed mean
       would then be a mean over whichever hours survived. Averaging the
       slot means first removes that composition effect.

    2. **`v`, its sampling variance.** Computed from the spread of that
       patient's *deseasonalized daily* levels divided by the number of
       observed days -- days, never readings. Readings five minutes apart
       are almost perfectly autocorrelated, so counting them would put `v`
       near zero, pin the shrinkage weight at 1, and silently switch the
       covariates off again for a completely different reason than before.

    3. **`mu_cov`, the covariate prediction**, cross-fitted, with `tau2` its
       residual variance corrected for errors-in-variables: `mu_own` is
       itself noisy, so the raw residual variance carries that noise and
       overstates how badly covariates predict the *true* level. Subtracting
       the mean sampling variance removes it.

    4. **`mu`, the shrinkage blend**, `w = tau2 / (tau2 + v)`. A patient with
       a full week gets `w` near 1 and their covariates contribute nothing,
       which is correct. A patient with one sparse night gets a small `w`
       and the covariates carry their level. That is the entire mechanism by
       which covariates earn their place, and it fires only where the
       patient's own trace is silent.

    `sigma` follows the same three-step pattern on the within-patient spread.
    The diurnal profile `d` is the patient's own slot profile, circularly
    smoothed and then shrunk toward the registered template by its own
    measured reliability -- see the inline comment at step 5, which is where
    the unsmoothed version was found to make held-out RMSE worse.

    **`fit_index` splits "who the pooled quantities are estimated from" from
    "who a surface is produced for".** Everything above that reaches across
    patients -- the covariate regressions and their `tau2`, the registered
    template, and the cohort medians standing in for unestimable patients --
    is computed from `fit_index` alone; every patient in `window_masked`
    still gets a surface. That is what lets one cluster's structural model be
    applied to the whole cohort, which is what a mixture of experts needs.
    Per-patient quantities (`mu_own`, the own profile, the observed spread)
    never involved other patients and are unaffected. None means the whole
    frame, i.e. the single-cohort behaviour.

    Returns
    -------
    dict with "surface" (DataFrame like window_masked), "scale" (Series),
    and the components: "mu", "mu_own", "mu_cov", "w", "sigma", "profile"
    (n x n_slots), "tau2_level", "registration".
    """
    index = window_masked.index
    fit = _as_fit_mask(fit_index, index)
    cube = to_day_cube(window_masked, n_slots)
    n_patients, n_days, _ = cube.shape
    obs = np.isfinite(cube)

    # -- 1. slot-balanced own level -----------------------------------------
    with np.errstate(invalid="ignore"):
        slot_mean = np.where(obs.any(axis=1), np.nansum(np.nan_to_num(cube), axis=1), np.nan)
    slot_count = obs.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        slot_mean = np.where(slot_count > 0, slot_mean / np.maximum(slot_count, 1), np.nan)
    with np.errstate(invalid="ignore"):
        mu_own = np.nanmean(slot_mean, axis=1)

    # -- own diurnal profile, then deseasonalized daily levels for v --------
    own_profile = slot_mean - mu_own[:, None]
    deseasonalized = cube - own_profile[:, None, :]
    with np.errstate(invalid="ignore"):
        daily_level = np.nanmean(np.where(obs, deseasonalized, np.nan), axis=2)
    days_observed = np.isfinite(daily_level).sum(axis=1)
    with np.errstate(invalid="ignore"):
        between_day_var = np.nanvar(daily_level, axis=1, ddof=1)
    fallback = np.nanmedian(between_day_var[fit])
    between_day_var = np.where(np.isfinite(between_day_var), between_day_var, fallback)
    v = between_day_var / np.maximum(days_observed, 1)
    v = np.where(days_observed >= 1, v, fallback)

    # -- 2. covariate model, cross-fitted, EIV-corrected --------------------
    C = _prepare_covariates(covariates, index)
    precision = 1.0 / np.clip(v, 1e-6, None)
    mu_cov, resid_var = _cross_fitted_linear(mu_own, C, precision, seed=seed, fit_mask=fit)
    tau2 = np.nan
    if np.isfinite(resid_var):
        tau2 = max(resid_var - np.nanmean(v[fit]), 0.1 * resid_var)
    if not np.isfinite(tau2) or tau2 <= 0:
        tau2 = np.nanvar(mu_own[fit], ddof=1)
        mu_cov = np.full(n_patients, np.nanmean(mu_own[fit]))

    # -- 3. shrink -----------------------------------------------------------
    w = tau2 / (tau2 + np.clip(v, 1e-6, None))
    mu = np.where(np.isfinite(mu_own), w * mu_own + (1 - w) * mu_cov, mu_cov)

    # -- 4. scale, same pattern ----------------------------------------------
    centred = cube - mu[:, None, None] - own_profile[:, None, :]
    with np.errstate(invalid="ignore"):
        sd_own = np.sqrt(np.nanmean(np.where(obs, centred ** 2, np.nan), axis=(1, 2)))
    n_obs_cells = obs.sum(axis=(1, 2))
    # An SD estimate's variance is sigma^2 / (2 * n_eff). n_eff here is the
    # number of independent *excursions*, not days and not readings: the
    # residual decorrelates over about 3 hours (measured), so a day carries
    # roughly 8 of them. Counting days would be as wrong in one direction as
    # counting 5-minute readings would be in the other.
    excursions_per_day = max(n_slots // 36, 1)
    v_sd = np.where(n_obs_cells > 1,
                    sd_own ** 2 / (2 * np.maximum(days_observed * excursions_per_day, 1)), np.nan)
    v_sd = np.where(np.isfinite(v_sd), v_sd, np.nanmedian(v_sd[fit]))
    sd_cov, sd_resid_var = _cross_fitted_linear(sd_own, C, 1.0 / np.clip(v_sd, 1e-6, None),
                                                seed=seed, fit_mask=fit)
    tau2_sd = max(sd_resid_var - np.nanmean(v_sd[fit]), 0.1 * sd_resid_var) if np.isfinite(sd_resid_var) else np.nan
    if not np.isfinite(tau2_sd) or tau2_sd <= 0:
        tau2_sd, sd_cov = np.nanvar(sd_own[fit], ddof=1), np.full(n_patients, np.nanmean(sd_own[fit]))
    w_sd = tau2_sd / (tau2_sd + np.clip(v_sd, 1e-6, None))
    sigma = np.where(np.isfinite(sd_own), w_sd * sd_own + (1 - w_sd) * sd_cov, sd_cov)
    sigma = np.clip(sigma, max(1e-3, 0.1 * np.nanmedian(sigma[fit])), None)

    # -- 5. diurnal profile: smoothed, then shrunk by its own reliability ---
    #
    # A raw slot mean rests on ~4 observed days, so an unsmoothed own profile
    # has a peak-to-trough of ~147 mg/dL against a true diurnal amplitude
    # nearer 108 -- most of that excess is sampling noise, and adding it to
    # the surface measurably *raises* held-out RMSE. Two corrections, in
    # order:
    #
    #   (a) a count-weighted circular moving average over `profile_smooth`
    #       slots. Circular because midnight is not an edge of the day, and
    #       count-weighted so slots with more observed days count for more
    #       and wholly unobserved slots borrow from their neighbours instead
    #       of falling back to the template.
    #   (b) empirical-Bayes shrinkage toward the registered template, by the
    #       reliability of the smoothed estimate: signal / (signal + noise),
    #       with noise = within-slot across-day variance / effective count
    #       and signal = the profile's own across-slot variance net of that
    #       noise. A patient whose profile is all noise shrinks to the
    #       template; one with a strong reproducible rhythm keeps their own.
    reg = register_profiles(cube, min_slots=min_slots,
                            fit_mask=None if fit_index is None else fit)
    template, lags, registered = reg["template"], reg["lags"], reg["registered"]
    target = np.zeros((n_patients, n_slots))
    for i in range(n_patients):
        if registered[i]:
            target[i] = np.roll(template, lags[i])

    half = max(int(profile_smooth) // 2, 1)
    kernel_idx = (np.arange(-half, half + 1)[None, :] + np.arange(n_slots)[:, None]) % n_slots
    counts = slot_count.astype(float)
    raw = np.where(counts > 0, np.nan_to_num(own_profile), 0.0)
    num = (raw * counts)[:, kernel_idx].sum(axis=2)
    den = counts[:, kernel_idx].sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)

    within_slot_var = np.nanmedian(np.where(np.isfinite(sd_own) & fit, sd_own, np.nan)) ** 2
    noise = within_slot_var / np.maximum(den, 1.0)
    signal = np.maximum(smoothed.var(axis=1, keepdims=True) - noise.mean(axis=1, keepdims=True), 0.0)
    reliability = signal / np.maximum(signal + noise, 1e-9)
    profile = reliability * smoothed + (1.0 - reliability) * target
    profile = profile - profile.mean(axis=1, keepdims=True)

    surface_cube = mu[:, None, None] + profile[:, None, :]
    surface = from_day_cube(np.repeat(surface_cube, n_days, axis=1)
                            if surface_cube.shape[1] == 1 else surface_cube, window_masked)

    return {
        "surface": surface,
        "scale": pd.Series(sigma, index=index, name="sigma"),
        "mu": pd.Series(mu, index=index), "mu_own": pd.Series(mu_own, index=index),
        "mu_cov": pd.Series(mu_cov, index=index), "w": pd.Series(w, index=index),
        "sigma_own": pd.Series(sd_own, index=index), "w_sigma": pd.Series(w_sd, index=index),
        "profile": pd.DataFrame(profile, index=index),
        "tau2_level": float(tau2), "registration": reg,
        "profile_reliability": pd.Series(reliability.mean(axis=1), index=index),
    }


# ---------------------------------------------------------------------------
# Donor-based initial fill of the residuals
# ---------------------------------------------------------------------------

def _local_blup(residual, L):
    """
    Best linear predictor of each missing residual from its nearest observed
    neighbour on each side, plus the weight that prediction carries.

    The residual behaves like an Ornstein-Uhlenbeck process -- measured
    autocorrelation 0.92 at 30 minutes, 0.59 at two hours, 0.37 at three,
    which is close to exp(-d / L) with L about 37 slots. For that process the
    conditional mean given the two bracketing observations is exact and
    closed-form: with a and b the distances to the left and right anchors and
    rho_a = exp(-a / L),

        w_left  = rho_a (1 - rho_b^2) / (1 - rho_{a+b}^2)
        w_right = rho_b (1 - rho_a^2) / (1 - rho_{a+b}^2)

    Three properties make this the right shape for a seed, and all three are
    what a plain `np.interp` gets wrong:

    - **Two close anchors barely shrink.** A cell one slot from observed data
      on both sides gets w_left + w_right ~ 1, so scattered Bernoulli
      masking reproduces linear interpolation instead of pulling 3% toward
      the surface, which an interpolation shrunk by the *nearest* distance
      alone would do.
    - **One anchor shrinks by distance.** At the edge of a record only one
      side exists and the weight is rho_a, decaying to 0.
    - **Deep inside a long gap both weights vanish**, so the prediction goes
      to 0 -- which in residual space is exactly the structural surface.
      The crossover between local continuity and covariate-conditioned
      structure is therefore set by a measured decorrelation length, not by
      a tuned constant.

    Returns
    -------
    (local, confidence): the prediction, and w_left + w_right in [0, 1]. The
    confidence is what the caller uses to decide how much room to leave for
    a cross-patient model -- see :func:`combine_local_and_model`.
    """
    n_rows, n_cols = residual.shape
    x = np.arange(n_cols)
    local = np.zeros_like(residual)
    confidence = np.zeros(residual.shape)
    for i in range(n_rows):
        y = residual[i]
        ok = np.isfinite(y)
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        pos = np.searchsorted(idx, x, side="left")
        has_left, has_right = pos > 0, pos < len(idx)
        li = idx[np.clip(pos - 1, 0, len(idx) - 1)]
        ri = idx[np.clip(pos, 0, len(idx) - 1)]
        a = np.where(has_left, x - li, np.inf)
        b = np.where(has_right, ri - x, np.inf)

        Li = L[i]
        ra = np.exp(-a / Li)
        rb = np.exp(-b / Li)
        denom = 1.0 - np.exp(-2.0 * (a + b) / Li)
        both = has_left & has_right
        with np.errstate(invalid="ignore", divide="ignore"):
            wl = np.where(both, ra * (1 - rb ** 2) / np.where(denom > 1e-12, denom, 1.0), 0.0)
            wr = np.where(both, rb * (1 - ra ** 2) / np.where(denom > 1e-12, denom, 1.0), 0.0)
        # a + b == 0 means the cell is itself observed: it is its own anchor.
        exact = both & ((a + b) <= 1e-12)
        wl = np.where(exact, 0.0, wl)
        wr = np.where(exact, 1.0, wr)
        # One-sided: the single-anchor predictor is just rho * that value.
        wl = np.where(has_left & ~has_right, ra, wl)
        wr = np.where(has_right & ~has_left, rb, wr)

        xl = np.where(has_left, y[li], 0.0)
        xr = np.where(has_right, y[ri], 0.0)
        local[i] = wl * xl + wr * xr
        confidence[i] = np.clip(wl + wr, 0.0, 1.0)
    return local, confidence


def sample_residual_bridges(residual, decay_length, n_draws: int = 20, seed: int = 0,
                            columns=None) -> np.ndarray:
    """
    Conditional draws of the missing residuals under the model `_local_blup`
    is the mean of.

    `_local_blup` returns E[r(t) | r(a), r(b)] for an Ornstein-Uhlenbeck
    residual with unit stationary variance and correlation exp(-d / L). Used
    alone it is a conditional *mean*, so a long gap comes back smooth and
    shrunk toward the surface: right for pointwise RMSE, wrong for anything
    that reads the spread of the readings (CV, time below range, the
    glucodensity). This draws from the conditional *distribution* instead.

    The draw is an exact OU bridge, simulated left to right. The process is
    Markov, so given the value just drawn at t - 1 and the right anchor b,
    r(t) is Gaussian with the same two-anchor weights at distances 1 and b - t:

        mean = alpha_a * r(t-1) + alpha_b * r(b)
        var  = (1 - rho_1^2)(1 - rho_b^2) / (1 - rho_1^2 rho_b^2)

    with rho_1 = exp(-1 / L) and rho_b = exp(-(b - t) / L). Chaining these
    steps gives every cell the marginal mean `_local_blup` returns and the
    marginal variance (1 - rho_a^2)(1 - rho_b^2) / (1 - rho_a^2 rho_b^2) with
    rho_a = exp(-(t - a) / L), plus the right serial correlation inside the
    gap. One-sided runs (a record edge) step as AR(1) from the anchor they have
    and relax to the stationary N(0, 1). The caller rescales by sigma(i).

    Parameters
    ----------
    residual : DataFrame or ndarray (n_rows, n_cols), NaN where missing.
    decay_length : per-row L in slots, e.g. ``seed_parts["decay_length"]``.
    columns : optional boolean mask over columns. Only missing runs touching
        at least one of these columns are drawn (a whole run is always drawn,
        so its bridge is conditioned on both anchors); other missing cells stay
        NaN. None draws every run.

    Returns
    -------
    ndarray (n_draws, n_rows, n_cols): observed residuals at observed cells,
    draws at the drawn missing cells.
    """
    R = np.asarray(residual, dtype=float)
    L = np.asarray(decay_length, dtype=float)
    n_rows, n_cols = R.shape
    rng = np.random.default_rng(seed)
    out = np.repeat(R[None, :, :], n_draws, axis=0)
    cols = np.ones(n_cols, dtype=bool) if columns is None else np.asarray(columns, dtype=bool)

    for i in range(n_rows):
        miss = ~np.isfinite(R[i])
        if not miss.any():
            continue
        change = np.flatnonzero(np.diff(miss.astype(np.int8))) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [n_cols]))
        rho1 = np.exp(-1.0 / L[i])
        for s, e in zip(starts, ends):
            if not miss[s] or not cols[s:e].any():
                continue
            has_left, has_right = s > 0, e < n_cols
            xb = R[i, e] if has_right else 0.0
            prev = np.full(n_draws, R[i, s - 1]) if has_left else None
            z = rng.standard_normal((e - s, n_draws))
            for k, t in enumerate(range(s, e)):
                if has_right:
                    rb = np.exp(-(e - t) / L[i])
                    if prev is not None:
                        den = 1.0 - rho1 ** 2 * rb ** 2
                        mean = (rho1 * (1 - rb ** 2) * prev + rb * (1 - rho1 ** 2) * xb) / den
                        var = (1 - rho1 ** 2) * (1 - rb ** 2) / den
                    else:
                        mean, var = rb * xb, 1.0 - rb ** 2
                elif prev is not None:
                    mean, var = rho1 * prev, 1.0 - rho1 ** 2
                else:
                    mean, var = 0.0, 1.0
                prev = mean + np.sqrt(max(var, 0.0)) * z[k]
                out[:, i, t] = prev
    return out


def impute_residual_draws(context: dict, n_draws: int = 20, seed: int = 0,
                          columns=None) -> np.ndarray:
    """
    Stochastic counterpart of ``restore(context["seed"], context)``: the
    structural surface plus sigma(i) times an OU-bridge draw of the residual,
    with the decay length L(i) the seed itself used. Shape
    (n_draws, n_rows, n_cols); observed cells are reproduced exactly.
    """
    residual = context["residual"]
    L = context["seed_parts"]["decay_length"].reindex(residual.index).to_numpy(float)
    draws = sample_residual_bridges(residual, L, n_draws=n_draws, seed=seed, columns=columns)
    surface = context["surface"].reindex(index=residual.index,
                                         columns=residual.columns).to_numpy(float)
    scale = context["scale"].reindex(residual.index).to_numpy(float)
    return surface[None] + scale[None, :, None] * draws


def _decay_lengths(residual, lags=(3, 6, 12, 24, 36, 48, 72)):
    """
    Per-patient exponential decay length of the residual autocorrelation.

    One number per patient: the L in rho(d) = exp(-d / L), fitted by least
    squares through the origin on log rho over the lags where rho is still
    positive enough to carry information. NaN where a patient has too little
    observed data to estimate it -- which is exactly when the neighbour blend
    downstream takes over.
    """
    n_rows = residual.shape[0]
    out = np.full(n_rows, np.nan)
    lags = np.asarray(lags, dtype=float)
    for i in range(n_rows):
        y = residual[i]
        rho = []
        for lag in lags.astype(int):
            a, b = y[:-lag], y[lag:]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 30:
                rho.append(np.nan)
                continue
            aa, bb = a[ok], b[ok]
            sa, sb = aa.std(), bb.std()
            rho.append(np.nan if sa < 1e-9 or sb < 1e-9
                       else float(np.mean((aa - aa.mean()) * (bb - bb.mean())) / (sa * sb)))
        rho = np.asarray(rho)
        use = np.isfinite(rho) & (rho > 0.05) & (rho < 0.999)
        if use.sum() >= 3:
            denom = float(np.sum(lags[use] * np.log(rho[use])))
            if denom < -1e-9:
                out[i] = -float(np.sum(lags[use] ** 2)) / denom
    return out


def build_residual_seed(residual, dynamics=None, n_slots=288, k_neighbors=10,
                        kernel_scale=1.0, fit_index=None):
    """
    Initial fill of the residual matrix: local evidence, discounted by how far
    away it is, at a discount rate borrowed from similar patients.

    **Why not slot-indexed donors.** The obvious donor scheme -- fill cell
    (patient, day, clock slot) from other curves at the same clock slot -- was
    built first and measured. It does not work on this cohort, for two
    independent reasons, both established rather than assumed:

    - *Across patients*, clock slot j is not the same wall-clock time
      (`check_alignment`: mean pairwise profile correlation 0.10 as stored
      against 0.60 after an optimal circular shift, with 74% of pairs needing
      more than a two-hour shift). A slot-indexed cross-patient donor is
      averaging different times of day together.
    - *Within a patient*, same-slot residuals across their own days correlate
      **-0.21**, not positively. That negative number is the arithmetic
      signature of centering: subtracting a slot mean estimated from about
      five days induces a correlation near -1/(n-1) among the residuals at
      that slot. It says the diurnal profile has already extracted every bit
      of same-slot information there was, and that a separate own-day donor
      term would subtract it a second time.

    **What is left, and what neighbours are actually good for.** The residual
    autocorrelation decays with distance -- measured on this cohort at r =
    0.92 at 30 minutes, 0.59 at two hours, 0.37 at three -- so the best
    per-cell predictor is the patient's own nearby observed residuals, shrunk
    toward zero by how far away they are. The seed is the two-anchor
    conditional mean of an OU residual (:func:`_local_blup`):

        seed(i, t) = alpha_a r(i, a) + alpha_b r(i, b),   rho(d) = exp(-d / L_i)

    with a and b the nearest observed cells on each side. (An earlier version
    used exp(-d / L_i) * interp_i(t) with d the distance to the *nearest*
    observed cell; it scores 57.93 against the two-anchor seed's 57.24 under
    gap masking on Dataset 1.)

    At the edge of a short gap rho is near 1 and this reproduces linear
    interpolation, the method that currently wins the comparison outright.
    Deep inside a long gap rho goes to 0 and the seed goes to 0, which
    restores exactly the structural surface. The crossover between local
    continuity and covariate-conditioned structure is therefore set by a
    measured decorrelation scale rather than by a tuned constant.

    The K nearest patients enter through **L_i alone**, blended in by
    precision. This is the one thing neighbours can contribute under broken
    alignment: `rc_log` is a *dynamics* descriptor -- wavelet energy shares,
    level-invariant by construction and approximately shift-invariant -- so
    neighbours in that space share how fast a trace decorrelates even though
    they share neither level nor phase with it. A patient with plenty of
    observed data estimates their own L and the neighbours barely matter; a
    sparse patient, whose gaps are exactly where the seed has to work
    hardest, borrows theirs.

    Returns
    -------
    `fit_index` restricts the **donor pool** -- which patients may lend a
    decay length, and which supply the cohort median fallback -- without
    restricting who receives a seed. It is the only cross-patient channel in
    this function, so it is the only thing that changes. None means the whole
    frame.

    Returns
    -------
    dict: "seed" (DataFrame, observed cells preserved as-is), "confidence"
    (DataFrame, how much of each cell's seed rests on observed data),
    "decay_length" (Series, the blended L in slots), "decay_own" (Series,
    before blending).
    """
    index = residual.index
    R = residual.to_numpy(dtype=float)
    own_L = _decay_lengths(R)
    n_obs = np.isfinite(R).sum(axis=1).astype(float)
    fit = _as_fit_mask(fit_index, index)
    cohort_L = (float(np.nanmedian(own_L[fit]))
                if np.isfinite(own_L[fit]).any() else 36.0)

    nbr_L = np.full(len(R), np.nan)
    if dynamics is not None and len(dynamics) > 2:
        D = dynamics.reindex(index)
        keep = D.notna().all(axis=1).to_numpy()
        if keep.sum() > 2:
            F = D.to_numpy(dtype=float)
            F = (F - np.nanmean(F[keep], axis=0)) / (np.nanstd(F[keep], axis=0) + 1e-9)
            rows = np.flatnonzero(keep)
            donor_rows = np.flatnonzero(keep & fit)
            if len(donor_rows) >= 2:
                G, GD = F[rows], F[donor_rows]
                d2 = ((G[:, None, :] - GD[None, :, :]) ** 2).sum(-1)
                # A patient is never their own donor. With a restricted pool
                # the matrix is no longer square, so the self-match is cleared
                # by identity rather than by the diagonal.
                d2 = np.where(rows[:, None] == donor_rows[None, :], np.inf, d2)
                kk = min(k_neighbors, len(donor_rows) - 1)
                nn = np.argsort(d2, axis=1)[:, :kk]
                dd = np.sqrt(np.take_along_axis(d2, nn, axis=1))
                bw = np.maximum(np.median(dd, axis=1, keepdims=True), 1e-9) * kernel_scale
                wts = np.exp(-0.5 * (dd / bw) ** 2)
                donor_L = own_L[donor_rows][nn]
                ok = np.isfinite(donor_L)
                num = np.where(ok, donor_L * wts, 0.0).sum(1)
                den = np.where(ok, wts, 0.0).sum(1)
                nbr_L[rows] = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    nbr_L = np.where(np.isfinite(nbr_L), nbr_L, cohort_L)

    # Precision blend: the own estimate is worth roughly its observed-cell
    # count against a nominal one-day-equivalent of evidence.
    w_own = n_obs / (n_obs + float(n_slots))
    w_own = np.where(np.isfinite(own_L), w_own, 0.0)
    L = w_own * np.nan_to_num(own_L, nan=cohort_L) + (1 - w_own) * nbr_L
    L = np.clip(L, 1.0, 10.0 * n_slots)

    local, confidence = _local_blup(R, L)
    seed = np.where(np.isfinite(R), R, local)
    seed = np.where(np.isfinite(seed), seed, 0.0)

    return {"seed": pd.DataFrame(seed, index=index, columns=residual.columns),
            "confidence": pd.DataFrame(confidence, index=index, columns=residual.columns),
            "decay_length": pd.Series(L, index=index),
            "decay_own": pd.Series(own_L, index=index)}


# ---------------------------------------------------------------------------
# Handing off from local evidence to the cross-patient model
# ---------------------------------------------------------------------------

def combine_local_and_model(model_residual, context):
    """
    Local evidence where there is any, the fitted model where there is not.

        r = local + (1 - confidence) * r_model

    Chained equations refit each round on the matrix the previous round
    completed, so a good initialization is progressively pulled toward
    whatever the column-wise regressions prefer. Measured on Dataset 1 (seed
    42) the dilution is not subtle: surface plus the two-anchor seed alone
    (``residual_only``) scores 57.24 under gap-realistic masking and 4.75 under
    Bernoulli, and running MICE ungated on top of it moves those to 66.48 and
    36.20. (The 57.9 / 5.2 / 66.4 / 36.9 quoted in earlier drafts were measured
    with the previous, nearest-distance seed; ``src.robustness.ablation_check``
    reproduces both sets.) `IterativeImputer` treats each time-step as an
    unordered cross-sectional feature, so it has no way to represent the
    local continuity the seed is built from, and averages it away.

    This is the protection: the seed's `confidence` is the weight the
    two-anchor BLUP puts on observed data, so `1 - confidence` is exactly the
    room the local predictor leaves. Near an observed cell the model gets no
    say and interpolation stands; deep inside a long gap confidence goes to 0
    and the model fills the whole of it, in place of the structural surface
    it would otherwise fall back to. Cross-patient information is used where
    it is the only information available, and nowhere else.
    """
    seed = context["seed"]
    conf = context["seed_parts"]["confidence"].reindex(
        index=model_residual.index, columns=model_residual.columns)
    base = seed.reindex(index=model_residual.index, columns=model_residual.columns)
    return base + (1.0 - conf) * model_residual.fillna(0.0)


# ---------------------------------------------------------------------------
# Seeding sklearn's chained equations
# ---------------------------------------------------------------------------

class SeededIterativeImputer(IterativeImputer):
    """
    `IterativeImputer` whose round-0 fill is supplied rather than computed.

    sklearn offers only mean/median/most_frequent/constant for the initial
    fill, all of them per-column constants. In residual space the column
    mean is approximately 0, so the stock initialization starts the chained
    equations from "this patient is exactly average at this time of day" --
    discarding the donor information before the first regression is fit.

    `_initial_imputation`'s second return value is the working matrix the
    chained equations iterate on, so overriding it substitutes the seed at
    missing cells and leaves everything else -- the regressions, the
    ordering, the convergence check -- to sklearn. Set `seed_` to an
    ndarray aligned with the matrix about to be passed to `fit`,
    `fit_transform` or `transform`; if it is None or its shape does not
    match, this degrades silently to the stock behaviour, so a version
    change in sklearn's private API costs accuracy rather than correctness.

    Note the caveat this does not remove: each round refits on the matrix
    completed by the previous round, so a strong seed is diluted over
    `max_iter` rounds toward whatever the conditional models prefer. That
    is why the structural surface is kept *outside* the imputer entirely
    rather than folded into the seed -- MICE can erode the seed, but it
    cannot touch the surface.
    """

    # No __init__ override: sklearn requires every constructor parameter to be
    # named explicitly in the signature, and `seed_` is a fitted-attribute-style
    # slot set by the caller rather than a hyperparameter, so get_params must
    # not see it.
    seed_ = None

    def _initial_imputation(self, X, in_fit=False):
        Xt, X_filled, mask, complete_mask = super()._initial_imputation(X, in_fit=in_fit)
        seed = getattr(self, "seed_", None)
        if seed is not None:
            seed = np.asarray(seed, dtype=float)
            if seed.shape == X_filled.shape:
                use = mask & np.isfinite(seed)
                X_filled = np.where(use, seed, X_filled)
        return Xt, X_filled, mask, complete_mask


def make_imputer(max_iter: int = 5, n_nearest_features: int | None = 10,
                 initial_strategy: str = "mean", random_state: int = 42,
                 seed_matrix=None) -> SeededIterativeImputer:
    """A `SeededIterativeImputer` with this project's standard settings."""
    imputer = SeededIterativeImputer(
        max_iter=max_iter, n_nearest_features=n_nearest_features,
        initial_strategy=initial_strategy, random_state=random_state,
    )
    imputer.seed_ = seed_matrix
    return imputer


# ---------------------------------------------------------------------------
# The residual context every MICE-family method shares
# ---------------------------------------------------------------------------

def prepare_residual_space(window_masked: pd.DataFrame,
                           covariates: pd.DataFrame | None = None,
                           dynamics: pd.DataFrame | None = None,
                           n_slots: int = 288, k_neighbors: int = 10,
                           profile_smooth: int = 12, seed: int = 0,
                           fit_index=None) -> dict:
    """
    Build the surface, the standardized residuals, and the donor seed once.

    Every MICE-family method in the comparison shares one masked window, so
    all of this is computed a single time and reused. Keeping it shared is
    also what keeps the comparison honest: `pooled`, `hard_cluster`,
    `soft_moe` and `covariate_mice` then differ only in how they model the
    residual, which is the routing question the comparison exists to ask.

    Everything is derived from `window_masked` and `covariates` -- never
    from the unmasked window -- so this inherits the same leak-safety
    discipline as `extract_routing_features`.

    `fit_index` narrows every cross-patient estimate to that subset while
    still returning a residual and a seed for every patient in
    `window_masked` -- see :func:`build_surface`. Passing one cluster's
    members produces that cluster's "expert": a complete residual context
    for the whole cohort, but one whose pooled structure was learned from
    the cluster alone.

    Returns
    -------
    dict: "residual" (standardized, NaN preserved), "seed" (residual with
    donor values at missing cells), "surface", "scale", plus "components"
    (build_surface's full output) for inspection.
    """
    parts = build_surface(window_masked, covariates, n_slots=n_slots,
                          profile_smooth=profile_smooth, seed=seed,
                          fit_index=fit_index)
    surface, scale = parts["surface"], parts["scale"]
    residual = (window_masked - surface).div(scale, axis=0)
    seed = build_residual_seed(residual, dynamics, n_slots=n_slots,
                               k_neighbors=k_neighbors, fit_index=fit_index)
    return {"residual": residual, "seed": seed["seed"], "surface": surface,
            "scale": scale, "components": parts, "seed_parts": seed}


def restore(residual_imputed: pd.DataFrame, context: dict) -> pd.DataFrame:
    """Undo the residual transform: y = surface + scale * residual."""
    surface, scale = context["surface"], context["scale"]
    out = residual_imputed.mul(scale.reindex(residual_imputed.index), axis=0)
    aligned = surface.reindex(index=residual_imputed.index, columns=residual_imputed.columns)
    # Plain addition on purpose: a column the imputer could not fill stays NaN
    # rather than silently becoming the surface, matching the "no information
    # to impute this from" convention in _fit_transform_iterative.
    return out + aligned
