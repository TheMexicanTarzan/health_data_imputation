import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class GroupParams:
    """Mean-curve parameters for one latent group."""
    a: float
    b: float
    c: float = 0.0  # used only for quadratic (t² coefficient)


# Default parameter ranges sampled per curve within each group
_LINEAR_DEFAULTS = dict(a_range=(1.5, 3.0), b_range=(0.5, 2.0))
_QUADRATIC_DEFAULTS = dict(a_range=(1.5, 3), b_range=(-4.0, -2.0), c_range=(3.0, 7.0))


def noise_std_profile(
    T: int,
    noise_std: float = 0.1,
    heteroscedastic: bool = False,
    sine: bool = False,
) -> np.ndarray:
    """
    Build the per-time-step noise standard-deviation profile used by
    generate_curves(). Factored out so other modules (e.g. theoretical
    error estimation) can reuse the exact same noise model without
    duplicating the formula.

    Returns
    -------
    ndarray of shape (T,)
    """
    if heteroscedastic:
        frac = np.linspace(0, 1, T)          # 0 -> 1 over the time grid
        if sine:
            # oscillate std in [0.1, 1.0]
            return 0.55 + 0.45 * np.sin(2 * np.pi * frac)
        # linearly ramp std from 0.1 to 1.0
        return 0.1 + 0.9 * frac
    return np.full(T, noise_std)


def generate_curves(
    n: int,
    T: int = 1440,
    proportion: float = 0.5,
    noise_std: float = 0.1,
    t_start: float = 0.0,
    t_end: float = 1.0,
    linear_params: Optional[dict] = None,
    quadratic_params: Optional[dict] = None,
    seed: Optional[int] = None,
    heteroscedastic: bool = False,
    sine: bool = False,
) -> dict:
    """
    Generate n functional curves belonging to two latent groups.

    Group 1 (linear):    Y_i(t) = a_i * t + b_i + ε_i(t)
    Group 2 (quadratic): Y_i(t) = a_i * t² + b_i * t + c_i + ε_i(t)

    Parameters
    ----------
    n           : total number of curves
    T           : number of time points (power of 2 recommended for DWT)
    proportion  : fraction of curves assigned to the linear group;
                  the remaining (1 - proportion) are quadratic
    noise_std   : standard deviation of i.i.d. Gaussian noise added to each curve
                  (ignored when heteroscedastic is True)
    t_start     : start of the time grid
    t_end       : end of the time grid
    linear_params    : override default parameter ranges for linear group
                       (keys: a_range, b_range)
    quadratic_params : override default parameter ranges for quadratic group
                       (keys: a_range, b_range, c_range)
    seed        : random seed for reproducibility
    heteroscedastic : if True, noise variance increases along the time axis
                      instead of being constant.  The standard deviation
                      grows linearly from 0.1 to 1.0 across the T time
                      steps (default) or oscillates when *sine* is True.
    sine        : if True (requires heteroscedastic=True), the noise
                  standard deviation oscillates sinusoidally in [0.1, 1.0]
                  instead of increasing linearly.

    Returns
    -------
    dict with keys:
        "linear"    : ndarray of shape (n_linear, T)
        "quadratic" : ndarray of shape (n_quadratic, T)
        "t"         : 1-D time grid of length T
        "labels"    : 1-D int array of length n  (0 = linear, 1 = quadratic)
        "n_linear"  : int
        "n_quadratic" : int
    """
    rng = np.random.default_rng(seed)

    lp = {**_LINEAR_DEFAULTS, **(linear_params or {})}
    qp = {**_QUADRATIC_DEFAULTS, **(quadratic_params or {})}

    n_linear = max(1, round(n * proportion))
    n_quadratic = n - n_linear

    t = np.linspace(t_start, t_end, T)

    # --- noise standard-deviation profile (shape: (T,)) ---
    std_profile = noise_std_profile(T, noise_std, heteroscedastic, sine)

    # --- linear group ---
    a = rng.uniform(*lp["a_range"], size=n_linear)
    b = rng.uniform(*lp["b_range"], size=n_linear)
    # broadcast: (n_linear,1) * (T,) → (n_linear, T)
    mu_linear = a[:, None] * t[None, :] + b[:, None]
    noise_linear = rng.normal(0, 1, size=(n_linear, T)) * std_profile[None, :]
    curves_linear = mu_linear + noise_linear

    # --- quadratic group ---
    a = rng.uniform(*qp["a_range"], size=n_quadratic)
    b = rng.uniform(*qp["b_range"], size=n_quadratic)
    c = rng.uniform(*qp["c_range"], size=n_quadratic)
    mu_quadratic = a[:, None] * t[None, :] ** 2 + b[:, None] * t[None, :] + c[:, None]
    noise_quadratic = rng.normal(0, 1, size=(n_quadratic, T)) * std_profile[None, :]
    curves_quadratic = mu_quadratic + noise_quadratic

    labels = np.array([0] * n_linear + [1] * n_quadratic, dtype=int)

    return {
        "linear": curves_linear,
        "quadratic": curves_quadratic,
        "t": t,
        "labels": labels,
        "n_linear": n_linear,
        "n_quadratic": n_quadratic,
    }
