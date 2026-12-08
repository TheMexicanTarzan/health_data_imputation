"""Glycaemic endpoints, glucodensity quantiles, W2 distance and participant-level bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd


# Bootstrap replicates for every participant-level interval.
DEFAULT_B = 200


N_QUANTILES = 100


QUANTILE_LEVELS = (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES


ENDPOINTS = ("mean", "cv", "tir", "tbr70", "tbr54", "tar180", "tar250")


ENDPOINT_LABELS = {
    "mean": "mean glucose (mg/dL)", "cv": "CV (%)", "tir": "TIR 70-180 (%)",
    "tbr70": "TBR <70 (%)", "tbr54": "TBR <54 (%)",
    "tar180": "TAR >180 (%)", "tar250": "TAR >250 (%)",
}


def endpoints(values: np.ndarray) -> dict:
    """Row-wise endpoints of an (n_rows, n_cells) array, ignoring NaN."""
    X = np.atleast_2d(np.asarray(values, dtype=float))
    ok = np.isfinite(X)
    n = ok.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(np.where(ok, X, np.nan), axis=1)
        sd = np.nanstd(np.where(ok, X, np.nan), axis=1, ddof=1)

        def pct(cond):
            return 100.0 * (cond & ok).sum(axis=1) / np.maximum(n, 1)

        out = {
            "mean": mean,
            "cv": 100.0 * sd / mean,
            "tir": pct((X >= 70) & (X <= 180)),
            "tbr70": pct(X < 70),
            "tbr54": pct(X < 54),
            "tar180": pct(X > 180),
            "tar250": pct(X > 250),
        }
        q = np.full((X.shape[0], N_QUANTILES), np.nan)
        use = n >= 2
        if use.any():
            q[use] = np.nanquantile(np.where(ok[use], X[use], np.nan), QUANTILE_LEVELS,
                                    axis=1).T
    bad = n < 2
    for k in out:
        out[k] = np.where(bad, np.nan, out[k])
    out["n"] = n
    out["quantiles"] = q
    return out


def w2(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Row-wise 2-Wasserstein distance between quantile functions (mg/dL)."""
    return np.sqrt(np.mean((np.atleast_2d(q1) - np.atleast_2d(q2)) ** 2, axis=1))


def cluster_weights(n_clusters: int, B: int = DEFAULT_B, seed: int = 0) -> np.ndarray:
    """Multinomial bootstrap counts over participants, shape (B, n)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=B)


def stratified_cluster_weights(strata: np.ndarray, B: int = DEFAULT_B, seed: int = 0) -> np.ndarray:
    """Bootstrap counts resampling participants within strata."""
    strata = np.asarray(strata)
    W = np.zeros((B, len(strata)), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for s in pd.unique(strata):
        idx = np.flatnonzero(strata == s)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=B)
    return W


def _ci(boot: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return (np.nan, np.nan)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def per_cluster_sums(values: pd.Series, clusters: pd.Series, order=None) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """Sum and count of the finite values per participant."""
    v = pd.to_numeric(values, errors="coerce")
    ok = v.notna()
    g = pd.DataFrame({"c": clusters[ok].to_numpy(), "v": v[ok].to_numpy()}).groupby("c")["v"]
    s, n = g.sum(), g.size()
    idx = pd.Index(order) if order is not None else s.index
    return (s.reindex(idx).fillna(0.0).to_numpy(float),
            n.reindex(idx).fillna(0).to_numpy(float), idx)


def weighted_mean_ci(sums: np.ndarray, counts: np.ndarray, W: np.ndarray,
                     alpha: float = 0.05) -> dict:
    """Pooled mean with a participant-bootstrap interval."""
    est = float(sums.sum() / counts.sum()) if counts.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (W @ sums) / (W @ counts)
    lo, hi = _ci(boot, alpha)
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "boot_se": float(np.nanstd(boot, ddof=1))}


def weighted_rmse_ci(sse: np.ndarray, counts: np.ndarray, W: np.ndarray,
                     alpha: float = 0.05, sse_ref: np.ndarray | None = None) -> dict:
    """Pooled RMSE with a participant-bootstrap interval."""
    tot = counts.sum()
    est = np.sqrt(sse.sum() / tot)
    with np.errstate(invalid="ignore", divide="ignore"):
        bn = W @ counts
        boot = np.sqrt((W @ sse) / bn)
        if sse_ref is not None:
            est = est - np.sqrt(sse_ref.sum() / tot)
            boot = boot - np.sqrt((W @ sse_ref) / bn)
    lo, hi = _ci(boot, alpha)
    return {"estimate": float(est), "ci_low": lo, "ci_high": hi,
            "boot_se": float(np.nanstd(boot, ddof=1))}


def fmt_ci(d: dict, digits: int = 2) -> str:
    """'est [lo, hi]' for tables."""
    f = f"{{:.{digits}f}}"
    return f"{f.format(d['estimate'])} [{f.format(d['ci_low'])}, {f.format(d['ci_high'])}]"
