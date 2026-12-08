"""Personalised reconstruction (PR): structural surface, two-anchor residual predictor, sampled version and alignment diagnostic."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


def to_day_cube(window: pd.DataFrame, n_slots: int = 288) -> np.ndarray:
    """Participants x days x slots array of a concatenated window."""
    n_patients, n_cols = window.shape
    if n_cols % n_slots:
        raise ValueError(
            f"window has {n_cols} columns, not a whole number of {n_slots}-slot "
            f"days -- to_day_cube cannot infer the day boundaries."
        )
    return window.to_numpy(dtype=float).reshape(n_patients, n_cols // n_slots, n_slots)


def day_cube_from_long(df_dia_dia: pd.DataFrame, id_col: str = "PtID",
                       day_col: str = "dia", value_prefix: str = "CGM_") -> tuple:
    """Participants x days x slots array from the daily table."""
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
    """Inverse of to_day_cube, restoring like's index and columns."""
    return pd.DataFrame(cube.reshape(cube.shape[0], -1), index=like.index, columns=like.columns)


def _as_fit_mask(fit_index, index) -> np.ndarray:
    """Normalize a fit_index into a boolean row mask over index."""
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
    """Whether clock slots mean the same time of day across participants."""
    n_patients, n_days, n_slots = cube.shape

    # -- individual and pooled profiles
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
        "within_median_lag_slots": (float(np.median(within[:, 2]))
                                    if len(within) else np.nan),
        "within_phase_stable_frac": (float((np.abs(within[:, 2]) <= 6).mean())
                                     if len(within) else np.nan),
        "cross_lag0": float(cross[:, 0].mean()),
        "cross_bestlag": float(cross[:, 1].mean()),
        "cross_lag_gain": float((cross[:, 1] - cross[:, 0]).mean()),
        "cross_phase_aligned_frac": float((np.abs(cross[:, 2]) <= 6).mean()),
    }
    if np.isfinite(inflation) and out["cross_lag_gain"] > 2 * inflation:
        out["verdict"] = "misaligned"
    elif out["cross_phase_aligned_frac"] > 0.5:
        out["verdict"] = "aligned"
    else:
        out["verdict"] = "partial"
    return out


def register_profiles(cube: np.ndarray, min_slots: int = 240, n_iter: int = 8,
                      amp_quantile: float = 0.25,
                      fit_mask: np.ndarray | None = None) -> dict:
    """Circular shift of each diurnal profile onto a shared template."""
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
        lags[idx] = current
    else:
        Zall = profiles[idx] / (profiles[idx].std(1, keepdims=True) + 1e-9)
        cc = np.fft.irfft(np.fft.rfft(Zall, axis=1) * np.conj(np.fft.rfft(template)),
                          n=n_slots, axis=1) / n_slots
        lags[idx] = cc.argmax(1)
    registered[idx] = True
    scale = np.median(profiles[template_idx].std(1))
    return {"lags": lags, "registered": registered, "template": template * scale}


def _cross_fitted_linear(y: np.ndarray, X: np.ndarray, weights: np.ndarray,
                         n_folds: int = 5, seed: int = 0,
                         fit_mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Out-of-fold predictions of y from X, and the residual variance."""
    n = len(y)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1) & np.isfinite(weights)
    fit_ok = ok if fit_mask is None else (ok & fit_mask)
    pred = np.full(n, np.nan)
    if fit_ok.sum() < 3 * X.shape[1] + 5:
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
    """Structural surface (shrunken level and diurnal profile) from the masked window."""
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

    # -- own diurnal profile, then deseasonalized daily levels for v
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

    # -- 3. shrink
    w = tau2 / (tau2 + np.clip(v, 1e-6, None))
    mu = np.where(np.isfinite(mu_own), w * mu_own + (1 - w) * mu_cov, mu_cov)

    # -- 4. scale, same pattern
    centred = cube - mu[:, None, None] - own_profile[:, None, :]
    with np.errstate(invalid="ignore"):
        sd_own = np.sqrt(np.nanmean(np.where(obs, centred ** 2, np.nan), axis=(1, 2)))
    n_obs_cells = obs.sum(axis=(1, 2))
    # Variance of an SD estimate: sigma^2 / (2 n_eff), with n_eff the number of independent excursions.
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

    # -- 5. diurnal profile: smoothed, then shrunk towards the registered template by its reliability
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


def _local_blup(residual, L):
    """Two-anchor predictor of each missing residual, and its weight."""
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
    """Draws from the conditional distribution of the missing residuals."""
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
    """Sampled PR: surface plus scaled bridge draws."""
    residual = context["residual"]
    L = context["seed_parts"]["decay_length"].reindex(residual.index).to_numpy(float)
    draws = sample_residual_bridges(residual, L, n_draws=n_draws, seed=seed, columns=columns)
    surface = context["surface"].reindex(index=residual.index,
                                         columns=residual.columns).to_numpy(float)
    scale = context["scale"].reindex(residual.index).to_numpy(float)
    return surface[None] + scale[None, :, None] * draws


def _decay_lengths(residual, lags=(3, 6, 12, 24, 36, 48, 72)):
    """Per-patient exponential decay length of the residual autocorrelation."""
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
    """Two-anchor residual predictor, with decay length borrowed from similar participants."""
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
                # A patient is never their own donor.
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


def combine_local_and_model(model_residual, context):
    """Local evidence where there is any, the fitted model where there is not."""
    seed = context["seed"]
    conf = context["seed_parts"]["confidence"].reindex(
        index=model_residual.index, columns=model_residual.columns)
    base = seed.reindex(index=model_residual.index, columns=model_residual.columns)
    return base + (1.0 - conf) * model_residual.fillna(0.0)


class SeededIterativeImputer(IterativeImputer):
    """IterativeImputer whose round-0 fill is supplied rather than computed."""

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
    """The chained-equations imputer used throughout."""
    imputer = SeededIterativeImputer(
        max_iter=max_iter, n_nearest_features=n_nearest_features,
        initial_strategy=initial_strategy, random_state=random_state,
    )
    imputer.seed_ = seed_matrix
    return imputer


def prepare_residual_space(window_masked: pd.DataFrame,
                           covariates: pd.DataFrame | None = None,
                           dynamics: pd.DataFrame | None = None,
                           n_slots: int = 288, k_neighbors: int = 10,
                           profile_smooth: int = 12, seed: int = 0,
                           fit_index=None) -> dict:
    """Surface, standardised residual and two-anchor seed."""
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
    return out + aligned
