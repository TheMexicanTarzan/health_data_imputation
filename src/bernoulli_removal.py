import numpy as np
from typing import Optional


def bernoulli_removal(
    curves: dict,
    p: float,
    seed: Optional[int] = None,
) -> dict:
    """
    Randomly remove observed time points from each curve via independent
    Bernoulli draws.  Each point Y_i(t) is set to NaN with probability p.

    Parameters
    ----------
    curves : dict returned by generate_curves()
              Must contain "linear" and "quadratic" ndarrays.
    p      : probability of removing a single observation (0 <= p < 1)
    seed   : random seed for reproducibility

    Returns
    -------
    dict with the same keys as the input, where "linear" and "quadratic"
    are copies with missing entries replaced by NaN.  The original arrays
    are not modified.  A new key "missing_mask" is added:
        "missing_mask": dict with "linear" and "quadratic" boolean arrays
                        of the same shape (True = removed).
    """
    if not (0.0 <= p < 1.0):
        raise ValueError(f"p must be in [0, 1), got {p}")

    rng = np.random.default_rng(seed)
    result = {k: v for k, v in curves.items()}  # shallow copy of metadata
    missing_mask = {}

    for group in ("linear", "quadratic"):
        original = curves[group]          # shape (n_group, T)
        mask = rng.random(original.shape) < p   # True where removed
        incomplete = original.astype(float).copy()
        incomplete[mask] = np.nan
        result[group] = incomplete
        missing_mask[group] = mask

    result["missing_mask"] = missing_mask
    return result
