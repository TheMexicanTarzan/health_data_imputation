import numpy as np
import pywt


def _interp(y):
    x = np.arange(len(y))
    valid = ~np.isnan(y)
    return np.interp(x, x[valid], y[valid])


def _mean_coeffs(coeff_list):
    return [
        np.mean([c[lvl] for c in coeff_list], axis=0)
        for lvl in range(len(coeff_list[0]))
    ]


def lg_impute(
    curves_missing: dict,
    cluster_labels: np.ndarray,
    wavelet: str = "db4",
    level: int = 6,
) -> dict:
    """
    Impute missing values via wavelet-domain cluster mean (Option B).

    For each cluster k:
      1. DWT every curve in the cluster (linearly interpolating NaNs first).
      2. Average coefficients across the cluster at each level.
      3. Reconstruct the cluster mean curve via inverse DWT.
      4. Replace NaN positions with the corresponding mean-curve value.

    Parameters
    ----------
    curves_missing : dict
        Same structure as the dict returned by generate_curves(), with NaN
        at missing positions in "linear" and "quadratic". May contain a
        "missing_mask" key (produced by bernoulli_removal), which is dropped
        in the output.
    cluster_labels : ndarray, shape (n_linear + n_quadratic,)
        Integer cluster assignment per curve, ordered linear-first then
        quadratic (matching the stacking order used when fitting k-means).
    wavelet : str
        Wavelet family passed to pywt (default: "db4").
    level : int
        Decomposition depth passed to pywt (default: 6).

    Returns
    -------
    dict with the same structure as curves_missing (minus "missing_mask"),
    with NaNs in "linear" and "quadratic" replaced by cluster mean values.
    """
    n_linear = curves_missing["n_linear"]
    linear = curves_missing["linear"]
    quadratic = curves_missing["quadratic"]
    T = linear.shape[1]

    # Stack all curves flat (linear first, then quadratic) to match
    # the ordering used when fitting k-means on the stacked X matrix.
    all_curves = np.vstack([linear, quadratic])

    # Compute one mean curve per cluster from all assigned curves.
    cluster_means = {}
    for k in np.unique(cluster_labels):
        idx = np.where(cluster_labels == k)[0]
        coeff_list = [
            pywt.wavedec(_interp(all_curves[i]), wavelet, level=level)
            for i in idx
        ]
        cluster_means[k] = pywt.waverec(_mean_coeffs(coeff_list), wavelet)[:T]

    def _impute(arr, labels):
        result = arr.copy()
        for i, k in enumerate(labels):
            missing = np.isnan(arr[i])
            result[i, missing] = cluster_means[k][missing]
        return result

    return {
        **{k: v for k, v in curves_missing.items()
           if k not in ("linear", "quadratic", "missing_mask")},
        "linear":    _impute(linear,    cluster_labels[:n_linear]),
        "quadratic": _impute(quadratic, cluster_labels[n_linear:]),
    }


def imputation_loss(curves, curves_missing, curves_imputed):
    """
    Average MSE at imputed positions only, per group.

    Parameters
    ----------
    curves : dict
        Original complete curves (ground truth), as returned by generate_curves().
    curves_missing : dict
        Curves with NaN at missing positions, as returned by bernoulli_removal().
        Used to identify which positions were imputed.
    curves_imputed : dict
        Output of lg_impute().

    Returns
    -------
    dict with keys "linear" and "quadratic", each containing the MSE
    averaged over all imputed positions in that group.
    """
    result = {}
    for group in ("linear", "quadratic"):
        mask = np.isnan(curves_missing[group])
        diff = curves[group][mask] - curves_imputed[group][mask]
        result[group] = np.mean(diff ** 2)
    return result
