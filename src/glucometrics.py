"""
Glycaemic endpoints, glucodensities, and the participant-level bootstrap the
revision analyses share.

Endpoints
---------
Every endpoint is computed over the finite readings of a row, so the same
function scores a reference day, a gapped day (observed readings only), and a
reconstructed day (observed readings plus imputed ones):

    mean     mean glucose, mg/dL
    cv       coefficient of variation, 100 * SD / mean (SD with ddof = 1)
    tir      % of readings in 70-180 mg/dL, inclusive
    tbr70    % below 70        tbr54    % below 54
    tar180   % above 180       tar250   % above 250

The **glucodensity** is the distribution of a row's readings, represented by
its quantile function on ``N_QUANTILES`` = 100 mid-point levels
(k - 0.5) / 100. For two distributions on the real line the 2-Wasserstein
distance is the L2 distance between quantile functions, so

    W2(F, G) = sqrt( mean_k (Q_F(p_k) - Q_G(p_k))^2 ).

Bootstrap
---------
Every resampling here is a *cluster* bootstrap over participants: a
participant contributes all of their days (or cells) or none. Rather than
re-running a statistic B times, each replicate is a vector of multinomial
counts over participants, and every statistic the analyses need is a ratio of
count-weighted sums (a mean, a pooled RMSE, a difference of either), so B
replicates are one matrix product. :func:`cluster_weights` draws the counts;
:func:`weighted_mean_ci` and :func:`weighted_rmse_ci` turn per-participant sums
into point estimates with percentile intervals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Bootstrap replicates for every participant-level interval in the revision.
# 200 keeps the analyses fast. The price is Monte Carlo noise in the percentile
# endpoints: for a roughly normal bootstrap distribution, a 2.5% / 97.5% endpoint
# has a Monte Carlo SE of about 0.19 bootstrap SEs at B = 200, against 0.085 at
# B = 1000 -- about a tenth of an interval's half-width (1.96 SEs), against
# about a twentieth.
DEFAULT_B = 200

N_QUANTILES = 100
QUANTILE_LEVELS = (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES

ENDPOINTS = ("mean", "cv", "tir", "tbr70", "tbr54", "tar180", "tar250")
ENDPOINT_LABELS = {
    "mean": "mean glucose (mg/dL)", "cv": "CV (%)", "tir": "TIR 70-180 (%)",
    "tbr70": "TBR <70 (%)", "tbr54": "TBR <54 (%)",
    "tar180": "TAR >180 (%)", "tar250": "TAR >250 (%)",
}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def endpoints(values: np.ndarray) -> dict:
    """
    Row-wise endpoints of a (n_rows, n_cells) array, ignoring NaN.

    Returns a dict of 1-D arrays keyed by :data:`ENDPOINTS`, plus "n" (finite
    readings per row) and "quantiles" (n_rows, N_QUANTILES). A row with fewer
    than two finite readings gets NaN throughout.
    """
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


# ---------------------------------------------------------------------------
# Participant-level cluster bootstrap
# ---------------------------------------------------------------------------

def cluster_weights(n_clusters: int, B: int = DEFAULT_B, seed: int = 0) -> np.ndarray:
    """
    (B, n_clusters) multinomial counts: how many times each participant is
    drawn in each bootstrap replicate. Row sums are n_clusters.
    """
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=B)


def stratified_cluster_weights(strata: np.ndarray, B: int = DEFAULT_B, seed: int = 0) -> np.ndarray:
    """
    (B, n_clusters) counts resampling participants *within* each stratum
    (e.g. trial arm), so every replicate keeps each arm's size fixed.
    """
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
    """Sum and count of the finite `values` per cluster, aligned on `order`."""
    v = pd.to_numeric(values, errors="coerce")
    ok = v.notna()
    g = pd.DataFrame({"c": clusters[ok].to_numpy(), "v": v[ok].to_numpy()}).groupby("c")["v"]
    s, n = g.sum(), g.size()
    idx = pd.Index(order) if order is not None else s.index
    return (s.reindex(idx).fillna(0.0).to_numpy(float),
            n.reindex(idx).fillna(0).to_numpy(float), idx)


def weighted_mean_ci(sums: np.ndarray, counts: np.ndarray, W: np.ndarray,
                     alpha: float = 0.05) -> dict:
    """
    Pooled mean = sum(sums) / sum(counts), with a cluster-bootstrap interval.

    `sums` and `counts` are per-participant; `W` is from :func:`cluster_weights`.
    Pass a *difference* of two methods' per-participant sums (same counts) to
    get a paired-difference interval.
    """
    est = float(sums.sum() / counts.sum()) if counts.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (W @ sums) / (W @ counts)
    lo, hi = _ci(boot, alpha)
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "boot_se": float(np.nanstd(boot, ddof=1))}


def weighted_rmse_ci(sse: np.ndarray, counts: np.ndarray, W: np.ndarray,
                     alpha: float = 0.05, sse_ref: np.ndarray | None = None) -> dict:
    """
    Pooled RMSE = sqrt(sum SSE / sum n) with a cluster-bootstrap interval.

    With `sse_ref` (another method's per-participant SSE on the *same* cells),
    returns the paired difference RMSE - RMSE_ref instead, resampled jointly so
    the interval reflects the pairing.
    """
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
