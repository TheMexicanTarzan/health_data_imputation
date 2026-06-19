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
    t_start     : start of the time grid
    t_end       : end of the time grid
    linear_params    : override default parameter ranges for linear group
                       (keys: a_range, b_range)
    quadratic_params : override default parameter ranges for quadratic group
                       (keys: a_range, b_range, c_range)
    seed        : random seed for reproducibility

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

    # --- linear group ---
    a = rng.uniform(*lp["a_range"], size=n_linear)
    b = rng.uniform(*lp["b_range"], size=n_linear)
    # broadcast: (n_linear,1) * (T,) → (n_linear, T)
    mu_linear = a[:, None] * t[None, :] + b[:, None]
    noise_linear = rng.normal(0, noise_std, size=(n_linear, T))
    curves_linear = mu_linear + noise_linear

    # --- quadratic group ---
    a = rng.uniform(*qp["a_range"], size=n_quadratic)
    b = rng.uniform(*qp["b_range"], size=n_quadratic)
    c = rng.uniform(*qp["c_range"], size=n_quadratic)
    mu_quadratic = a[:, None] * t[None, :] ** 2 + b[:, None] * t[None, :] + c[:, None]
    noise_quadratic = rng.normal(0, noise_std, size=(n_quadratic, T))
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
