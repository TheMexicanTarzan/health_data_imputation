"""
Numerical checks behind the revision's "checks and fixes" items.

check_two_anchor_formula
    Does `_local_blup` implement

        r_hat(t) = alpha_a r(a) + alpha_b r(b),
        alpha_a = rho_a (1 - rho_b^2) / (1 - rho_a^2 rho_b^2),
        alpha_b = rho_b (1 - rho_a^2) / (1 - rho_a^2 rho_b^2),
        rho_a = exp(-(t - a) / L),  rho_b = exp(-(b - t) / L) ?

    Compared three ways on random gapped rows: against the formula typed out
    directly, and against exact Gaussian conditioning of an OU process on
    *every* observed cell (dense covariance exp(-|s - t| / L)). The second
    comparison is the substantive one: it confirms that two anchors are all
    an OU conditional mean needs (the Markov property), so nothing is lost by
    ignoring the readings beyond them.

check_bridge
    Do the OU-bridge draws of `sample_residual_bridges` have the seed as their
    mean and (1 - rho_a^2)(1 - rho_b^2) / (1 - rho_a^2 rho_b^2) as their
    variance, cell by cell?
"""

from __future__ import annotations

import numpy as np

from src.residual_imputation import _local_blup, sample_residual_bridges


def _random_gapped_rows(n_rows: int, n_cols: int, L: np.ndarray, seed: int):
    """OU rows with a few contiguous gaps each, plus one gap at each record edge."""
    rng = np.random.default_rng(seed)
    phi = np.exp(-1.0 / L)
    X = np.empty((n_rows, n_cols))
    X[:, 0] = rng.standard_normal(n_rows)
    for t in range(1, n_cols):
        X[:, t] = phi * X[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(n_rows)
    R = X.copy()
    for i in range(n_rows):
        for _ in range(4):
            length = int(rng.integers(1, 60))
            s = int(rng.integers(1, n_cols - length - 1))
            R[i, s:s + length] = np.nan
    R[0, :7] = np.nan           # left edge: one anchor only
    R[1, -9:] = np.nan          # right edge: one anchor only
    return X, R


def check_two_anchor_formula(n_rows: int = 40, n_cols: int = 400, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    L = rng.uniform(10, 60, n_rows)
    _, R = _random_gapped_rows(n_rows, n_cols, L, seed)
    local, _ = _local_blup(R, L)

    x = np.arange(n_cols)
    max_formula, max_gp, n_cells = 0.0, 0.0, 0
    for i in range(n_rows):
        obs = np.flatnonzero(np.isfinite(R[i]))
        mis = np.flatnonzero(~np.isfinite(R[i]))
        if mis.size == 0:
            continue
        # (1) the formula, typed out from the revision request
        pos = np.searchsorted(obs, mis)
        direct = np.empty(mis.size)
        for k, (t, p) in enumerate(zip(mis, pos)):
            if 0 < p < obs.size:
                a, b = obs[p - 1], obs[p]
                ra, rb = np.exp(-(t - a) / L[i]), np.exp(-(b - t) / L[i])
                den = 1 - ra ** 2 * rb ** 2
                direct[k] = (ra * (1 - rb ** 2) * R[i, a] + rb * (1 - ra ** 2) * R[i, b]) / den
            elif p == 0:
                direct[k] = np.exp(-(obs[0] - t) / L[i]) * R[i, obs[0]]
            else:
                direct[k] = np.exp(-(t - obs[-1]) / L[i]) * R[i, obs[-1]]
        max_formula = max(max_formula, np.abs(direct - local[i, mis]).max())
        # (2) exact conditioning on all observed cells
        K = np.exp(-np.abs(x[:, None] - x[None, :]) / L[i])
        Koo = K[np.ix_(obs, obs)]
        Kmo = K[np.ix_(mis, obs)]
        gp = Kmo @ np.linalg.solve(Koo, R[i, obs])
        max_gp = max(max_gp, np.abs(gp - local[i, mis]).max())
        n_cells += mis.size
    return {"cells_checked": int(n_cells),
            "max_abs_diff_vs_formula": float(max_formula),
            "max_abs_diff_vs_full_gaussian_conditioning": float(max_gp)}


def check_bridge(n_draws: int = 20000, seed: int = 1) -> dict:
    """One interior gap and one edge gap, many draws, moments against theory."""
    L = np.array([30.0, 30.0])
    n_cols = 200
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((2, n_cols))
    R[0, 60:140] = np.nan       # interior: anchors at 59 and 140
    R[1, 150:] = np.nan         # right edge: anchor at 149 only
    draws = sample_residual_bridges(R, L, n_draws=n_draws, seed=seed)
    local, _ = _local_blup(R, L)

    t = np.arange(60, 140)
    ra, rb = np.exp(-(t - 59) / 30.0), np.exp(-(140 - t) / 30.0)
    var_theory = (1 - ra ** 2) * (1 - rb ** 2) / (1 - ra ** 2 * rb ** 2)
    m0, v0 = draws[:, 0, t].mean(0), draws[:, 0, t].var(0)
    t1 = np.arange(150, n_cols)
    r1 = np.exp(-(t1 - 149) / 30.0)
    m1, v1 = draws[:, 1, t1].mean(0), draws[:, 1, t1].var(0)
    se = 1 / np.sqrt(n_draws)
    return {
        "n_draws": n_draws,
        "interior_max_abs_mean_minus_seed": float(np.abs(m0 - local[0, t]).max()),
        "interior_max_rel_var_error": float(np.abs(v0 / var_theory - 1).max()),
        "edge_max_abs_mean_minus_seed": float(np.abs(m1 - local[1, t1]).max()),
        "edge_max_rel_var_error": float(np.abs(v1 / (1 - r1 ** 2) - 1).max()),
        "monte_carlo_se_of_mean": float(se),
    }


if __name__ == "__main__":
    print(check_two_anchor_formula())
    print(check_bridge())
