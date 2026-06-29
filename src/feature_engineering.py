import numpy as np


def wavelet_energy_contributions(curves_dwt):
    """
    Compute the relative energy contribution of each wavelet detail level.

    AC_j = ||d_j||^2
    RC_j = AC_j / sum_j(AC_j)

    The approximation coefficients (index 0 in each wavedec output) are excluded,
    making the result invariant to vertical shifts.

    Parameters
    ----------
    curves_dwt : dict
        Maps class names to lists of pywt.wavedec outputs.
        Each decomposition: [cA_J, cD_J, cD_{J-1}, ..., cD_1].

    Returns
    -------
    dict
        Same keys as curves_dwt. Values are arrays of shape (n_curves, J)
        where J is the number of detail levels. Each row sums to 1.
    """
    result = {}
    for cls, decompositions in curves_dwt.items():
        contributions = []
        for coefs in decompositions:
            detail_coefs = coefs[1:]  # exclude approximation coefficients
            ac = np.array([np.sum(d ** 2) for d in detail_coefs])
            total = ac.sum()
            rc = ac / total if total > 0 else np.zeros_like(ac, dtype=float)
            # contributions.append(rc)
            contributions.append(np.log(rc/(1-rc+1e-6)))
        result[cls] = np.array(contributions)
    return result


def mean_coefficient(curves_dwt):
    """
    Compute the mean coefficient of each wavelet detail level.
    """
    result = {}
    for cls, decompositions in curves_dwt.items():
        contributions = []
        for coefs in decompositions:
            detail_coefs = coefs[1:]  # exclude approximation coefficients
            ac = np.array([np.mean(d) for d in detail_coefs])
            contributions.append(ac)
        result[cls] = np.array(contributions)
    return result