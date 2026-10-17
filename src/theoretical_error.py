"""
Theoretical Error Estimation
============================
Monte Carlo estimate of the irreducible imputation error implied by the
known noise model in curve_generator.py.

Since Y_i(t) = mu_group(t) + eps_i(t) with eps_i(t) ~ N(0, sigma(t)^2), no
imputation method can achieve an expected squared error below
Var(eps_i(t)) = sigma(t)^2 at each time step, even one that knew the true
mean curve exactly. This module estimates that floor by Monte Carlo
simulation of the noise process, reusing the exact noise_std_profile used
to generate the synthetic curves so the estimate stays consistent with
curve_generator.py instead of duplicating its formula.
"""

import numpy as np

from curve_generator import noise_std_profile


def monte_carlo_theoretical_error(
    T: int = 1440,
    noise_std: float = 0.1,
    heteroscedastic: bool = False,
    sine: bool = False,
    n_mc: int = 10_000,
    seed: int | None = None,
) -> dict:
    """
    Estimate the theoretical (irreducible) imputation error per time step
    via Monte Carlo simulation of the noise process.

    Parameters
    ----------
    T               : number of time points (must match the curves being
                      compared against)
    noise_std       : standard deviation of i.i.d. Gaussian noise
                      (ignored when heteroscedastic is True)
    heteroscedastic : whether noise variance varies over the time axis
    sine            : whether the heteroscedastic profile oscillates
                      instead of ramping linearly (see noise_std_profile)
    n_mc            : number of Monte Carlo noise draws per time step
    seed            : random seed for reproducibility

    Returns
    -------
    dict with keys:
        "mse" : ndarray, shape (T,) — Monte Carlo estimate of
                Var(eps(t)), the theoretical floor for imputation MSE
        "std" : ndarray, shape (T,) — sqrt(mse), on the same scale as
                the residuals themselves
    """
    rng = np.random.default_rng(seed)
    std_profile = noise_std_profile(T, noise_std, heteroscedastic, sine)

    # (n_mc, T) draws of eps(t) ~ N(0, std_profile(t)^2)
    noise_samples = rng.normal(0, 1, size=(n_mc, T)) * std_profile[None, :]

    mse = np.mean(noise_samples ** 2, axis=0)
    return {"mse": mse, "std": np.sqrt(mse)}
