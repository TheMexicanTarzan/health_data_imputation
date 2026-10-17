import numpy as np
import ot
import pywt
from hapc import single_pcghal
from hyperimpute.plugins.imputers import Imputers
from joblib import Parallel, delayed

# Optional GPU backend — falls back to CPU gracefully.
# We test cp.random.RandomState() because POT's CuPy backend init calls it,
# and it requires curand (which may be missing even if CuPy imports fine).
try:
    import cupy as cp
    cp.zeros(1)                # basic CUDA init
    cp.random.RandomState()    # requires curand — same call POT makes
    _HAS_CUPY = True
except Exception:              # ImportError, DynamicLibNotFoundError, etc.
    _HAS_CUPY = False


def _interp(y):
    x = np.arange(len(y))
    valid = ~np.isnan(y)
    return np.interp(x, x[valid], y[valid])


def _mean_coeffs(coeff_list):
    return [
        np.mean([c[lvl] for c in coeff_list], axis=0)
        for lvl in range(len(coeff_list[0]))
    ]


def lg_mean_func_impute(
    curves_missing: dict,
    cluster_labels: np.ndarray,
    wavelet: str = "haar",
    level: int = 8,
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


def lg_hapc_impute(
    curves_missing: dict,
    cluster_labels: np.ndarray,
    max_degree: int = 1,
    npc: int = 5,
    lam: float = 0.01,
    max_iter: int = 200,
) -> dict:
    """
    Impute missing values via group-specific regression (Option C).

    For each cluster k:
      1. Collect all curves in the cluster.
      2. Fit a regression model (HAPC) on observed entries.
      3. Predict missing values using the fitted model.
      4. Replace NaNs with regression predictions.

    Parameters
    ----------
    curves_missing : dict
        Same structure as the dict returned by generate_curves(), with NaN
        at missing positions in "linear" and "quadratic".
    cluster_labels : ndarray
        Integer cluster assignment per curve, ordered linear-first then
        quadratic (matching the stacking order used when fitting k-means).
    max_degree : int
        Max interaction degree for HAPC basis expansion.
    npc : int
        Number of principal components to retain.
    lam : float
        Regularization parameter for HAPC.
    max_iter : int
        Maximum PGD iterations passed to single_pcghal.

    Returns
    -------
    dict with the same structure as curves_missing (minus "missing_mask"),
    with NaNs replaced by regression predictions.
    """
    n_linear = curves_missing["n_linear"]
    linear = curves_missing["linear"]
    quadratic = curves_missing["quadratic"]
    T = linear.shape[1]

    # Stack all curves flat (linear first, then quadratic)
    all_curves = np.vstack([linear, quadratic])
    X_full = np.arange(T).reshape(-1, 1)  # full time grid for predictions

    # Fit one regression per cluster; store predictions on the full time grid
    cluster_preds = {}
    for k in np.unique(cluster_labels):
        idx = np.where(cluster_labels == k)[0]
        X = np.arange(T).reshape(-1, 1)  # time index as predictor
        Y = all_curves[idx]              # curves in this cluster

        # Average observed values per time step — caps X_obs at T rows regardless
        # of cluster size (avoids HAL basis matrix growing to O(n_curves * T)^2)
        X_obs, Y_obs = [], []
        for t in range(T):
            observed = Y[:, t][~np.isnan(Y[:, t])]
            if len(observed) > 0:
                X_obs.append([t])
                Y_obs.append(np.mean(observed))
        X_obs = np.array(X_obs)
        Y_obs = np.array(Y_obs)

        # single_pcghal returns a NamedTuple; pass predict= to get predictions
        hapc_result = single_pcghal(X_obs, Y_obs,
                                    max_degree=max_degree,
                                    npcs=npc,
                                    lambda_=lam,
                                    predict=X_full,
                                    max_iter=max_iter)
        cluster_preds[k] = hapc_result.predictions.flatten()

    def _impute(arr, labels):
        result = arr.copy()
        for i, k in enumerate(labels):
            missing = np.isnan(arr[i])
            if np.any(missing):
                result[i, missing] = cluster_preds[k][missing]
        return result

    return {
        **{k: v for k, v in curves_missing.items()
           if k not in ("linear", "quadratic", "missing_mask")},
        "linear":    _impute(linear,    cluster_labels[:n_linear]),
        "quadratic": _impute(quadratic, cluster_labels[n_linear:]),
    }


def lg_hyperimpute_impute(
    curves_missing: dict,
    cluster_labels: np.ndarray,
    imputer_name: str = "hyperimpute",
) -> dict:
    """
    Impute missing values via cluster-specific HyperImpute.

    For each cluster k:
    1. Collect all curves in the cluster.
    2. fit_transform the cluster data in one pass.
    3. Write imputed values back and split into linear/quadratic.
    """
    n_linear = curves_missing["n_linear"]
    linear = curves_missing["linear"]
    quadratic = curves_missing["quadratic"]

    all_curves = np.vstack([linear, quadratic])
    result_all = all_curves.copy()

    for k in np.unique(cluster_labels):
        idx = np.where(cluster_labels == k)[0]
        imputer = Imputers().get(imputer_name)
        imputed = imputer.fit_transform(all_curves[idx])
        result_all[idx] = np.array(imputed)

    return {
        **{k: v for k, v in curves_missing.items()
           if k not in ("linear", "quadratic", "missing_mask")},
        "linear":    result_all[:n_linear],
        "quadratic": result_all[n_linear:],
    }

def _twi_single_curve(y, p=5, n1=None, reg=0.1, tol=1e-4, max_iter=100):
    """
    Temporal Wasserstein Imputation for a single 1-D time series.

    Fills NaN positions by alternating minimization:
      Step A – solve entropy-regularized OT (Sinkhorn) between
               rolling-window distributions before/after cutoff n1.
      Step B – update missing values as weighted averages derived
               from the transport coupling matrix.

    When CuPy is available the cost-matrix computation and Sinkhorn
    solver run on the GPU (float32).  Otherwise falls back to CPU.

    Parameters
    ----------
    y : ndarray, shape (T,)
        Time series with NaN at missing positions.
    p : int
        Rolling-window length (embedding dimension).
    n1 : int or None
        Cutoff index separating pre/post segments.  Defaults to T // 2.
    reg : float
        Entropy regularization for the Sinkhorn solver.
    tol : float
        Convergence threshold on the missing-value update.
    max_iter : int
        Maximum alternating-minimization iterations.

    Returns
    -------
    ndarray, shape (T,) – the series with NaN positions filled.
    """
    T = len(y)
    missing_idx = np.where(np.isnan(y))[0]

    # Nothing to impute
    if len(missing_idx) == 0:
        return y.copy()

    # Initialize missing values via linear interpolation
    y_filled = _interp(y).copy()

    if n1 is None:
        n1 = T // 2

    # Ensure we have enough data points in each segment for rolling windows
    n1 = max(p, min(n1, T - p))

    # Pre-compute a boolean mask for fast missing-index lookup
    is_missing = np.zeros(T, dtype=bool)
    is_missing[missing_idx] = True

    # Pre-cutoff / post-cutoff window counts (constant across iterations)
    n_pre = n1 - p + 1
    n_post = T - n1 - p + 1

    if n_pre < 1 or n_post < 1:
        return y_filled

    # Identify "mutable" windows — those containing at least one missing
    # value.  Only these windows change between iterations, so we can skip
    # recomputing the cost matrix entries for immutable×immutable pairs.
    pre_mutable = np.array(
        [np.any(is_missing[i:i + p]) for i in range(n_pre)]
    )
    post_mutable = np.array(
        [np.any(is_missing[n1 + k:n1 + k + p]) for k in range(n_post)]
    )

    C = None  # lazily allocated on first iteration
    use_gpu = _HAS_CUPY

    for iteration in range(max_iter):
        w_old = y_filled[missing_idx].copy()

        # --- Build rolling-window vectors via stride tricks ---
        X_pre = np.lib.stride_tricks.sliding_window_view(
            y_filled[:n1], p
        ).copy().astype(np.float32)  # (n_pre, p)
        X_post = np.lib.stride_tricks.sliding_window_view(
            y_filled[n1:], p
        ).copy().astype(np.float32)  # (n_post, p)

        # --- Step A: Optimal transport plan ---
        if use_gpu:
            # GPU path: cost matrix + Sinkhorn on device
            X_pre_g = cp.asarray(X_pre)
            X_post_g = cp.asarray(X_post)

            if C is None:
                C_g = ot.dist(X_pre_g, X_post_g, metric='sqeuclidean')
            else:
                C_g = cp.asarray(C)
                if np.any(pre_mutable):
                    C_g[pre_mutable] = ot.dist(
                        X_pre_g[pre_mutable], X_post_g,
                        metric='sqeuclidean',
                    )
                immut_pre = ~pre_mutable
                if np.any(immut_pre) and np.any(post_mutable):
                    C_g[cp.ix_(cp.asarray(immut_pre),
                               cp.asarray(post_mutable))] = ot.dist(
                        X_pre_g[immut_pre], X_post_g[post_mutable],
                        metric='sqeuclidean',
                    )

            a_g = cp.ones(n_pre, dtype=cp.float32) / n_pre
            b_g = cp.ones(n_post, dtype=cp.float32) / n_post
            Pi_g = ot.sinkhorn(a_g, b_g, C_g, reg,
                               numItermax=1000, warn=False)

            # Bring results back to CPU for scatter-add step
            Pi = cp.asnumpy(Pi_g).astype(np.float64)
            C = cp.asnumpy(C_g)
        else:
            # CPU path (original logic, now float32 cost matrix)
            if C is None:
                C = ot.dist(X_pre, X_post, metric='sqeuclidean')
            else:
                if np.any(pre_mutable):
                    C[pre_mutable] = ot.dist(
                        X_pre[pre_mutable], X_post, metric='sqeuclidean'
                    )
                immut_pre = ~pre_mutable
                if np.any(immut_pre) and np.any(post_mutable):
                    C[np.ix_(immut_pre, post_mutable)] = ot.dist(
                        X_pre[immut_pre], X_post[post_mutable],
                        metric='sqeuclidean',
                    )

            a = np.ones(n_pre, dtype=np.float32) / n_pre
            b = np.ones(n_post, dtype=np.float32) / n_post
            Pi = ot.sinkhorn(a, b, C, reg, numItermax=1000, warn=False)

        # --- Step B: Update missing values (vectorized, stays on CPU) ---
        new_values = np.zeros(T)
        weights = np.zeros(T)

        # Forward mapping: barycentric projection pre → post
        # cond_post[i, :] = (Pi[i,:] @ X_post) / row_sum[i]  →  shape (n_pre, p)
        row_sums = Pi.sum(axis=1, keepdims=True)
        valid_rows = (row_sums.ravel() > 1e-15)
        if np.any(valid_rows):
            cond_post = np.zeros((n_pre, p))
            cond_post[valid_rows] = (
                Pi[valid_rows] @ X_post / row_sums[valid_rows]
            )
            # Vectorized scatter-add: window i covers time indices i..i+p-1
            vr_idx = np.where(valid_rows)[0]
            # Build flat index array: for each valid window i, offsets 0..p-1
            flat_idx = (vr_idx[:, None] + np.arange(p)[None, :]).ravel()
            np.add.at(new_values, flat_idx, cond_post[valid_rows].ravel())
            np.add.at(weights, flat_idx, 1.0)

        # Backward mapping: barycentric projection post → pre
        col_sums = Pi.sum(axis=0, keepdims=True)
        valid_cols = (col_sums.ravel() > 1e-15)
        if np.any(valid_cols):
            cond_pre = np.zeros((n_post, p))
            cond_pre[valid_cols] = (
                Pi[:, valid_cols].T @ X_pre / col_sums[:, valid_cols].T
            )
            # Vectorized scatter-add: post-window k covers n1+k..n1+k+p-1
            vc_idx = np.where(valid_cols)[0]
            flat_idx = (n1 + vc_idx[:, None] + np.arange(p)[None, :]).ravel()
            np.add.at(new_values, flat_idx, cond_pre[valid_cols].ravel())
            np.add.at(weights, flat_idx, 1.0)

        # Update only at missing positions that received transport info
        update_mask = is_missing & (weights > 0)
        y_filled[update_mask] = new_values[update_mask] / weights[update_mask]

        # --- Convergence check ---
        w_new = y_filled[missing_idx]
        if np.max(np.abs(w_new - w_old)) < tol:
            break

    return y_filled


def lg_twi_impute(
    curves_missing: dict,
    cluster_labels: np.ndarray,
    p: int = 5,
    n1: int | None = None,
    reg: float = 0.1,
    tol: float = 1e-4,
    max_iter: int = 100,
) -> dict:
    """
    Impute missing values via Temporal Wasserstein Imputation (TWI).

    TWI is a nonparametric method that fills gaps in each time series by
    minimizing the Wasserstein distance between rolling-window distributions
    constructed from the pre-cutoff and post-cutoff segments of the series.
    An alternating minimization algorithm iterates between solving an
    entropy-regularized optimal transport problem (Sinkhorn) and updating
    the missing values as weighted barycentres from the transport plan.

    Parameters
    ----------
    curves_missing : dict
        Same structure as the dict returned by generate_curves(), with NaN
        at missing positions in "linear" and "quadratic".
    cluster_labels : ndarray
        Accepted for API consistency with other lg_*_impute functions but
        **not used** — TWI operates on each curve independently.
    p : int
        Rolling-window (embedding) dimension (default: 5).
    n1 : int or None
        Cutoff time index splitting pre/post segments.  Defaults to T // 2.
    reg : float
        Entropy regularization for the Sinkhorn OT solver (default: 0.1).
    tol : float
        Convergence threshold for the alternating minimization (default: 1e-4).
    max_iter : int
        Maximum alternating-minimization iterations per curve (default: 100).

    Returns
    -------
    dict with the same structure as curves_missing (minus "missing_mask"),
    with NaNs replaced by TWI-imputed values.
    """
    n_linear = curves_missing["n_linear"]
    linear = curves_missing["linear"]
    quadratic = curves_missing["quadratic"]

    # Process all curves in parallel across CPU cores.
    # GPU Sinkhorn (if available) is called inside each worker; the GIL is
    # released during CuPy kernel execution so GPU + CPU overlap naturally.
    all_curves = np.vstack([linear, quadratic])
    imputed = Parallel(n_jobs=-1, backend="loky")(
        delayed(_twi_single_curve)(row, p=p, n1=n1, reg=reg,
                                   tol=tol, max_iter=max_iter)
        for row in all_curves
    )
    imputed = np.array(imputed)

    return {
        **{k: v for k, v in curves_missing.items()
           if k not in ("linear", "quadratic", "missing_mask")},
        "linear":    imputed[:n_linear],
        "quadratic": imputed[n_linear:],
    }

def lg_mice_impute(
    curves_missing: dict,
    cluster_labels: np.ndarray,
    max_iter: int = 10,
    n_nearest_features: int | None = 10,
    initial_strategy: str = "mean",
    seed: int | None = None,
) -> dict:
    """
    Impute missing values via MICE (Multiple Imputation by Chained Equations).

    For each cluster k:
      1. Collect all curves in the cluster (each column is a time point).
      2. Fit sklearn's IterativeImputer (MICE) on the cluster's data.
      3. Replace NaN positions with the imputed values.

    Parameters
    ----------
    curves_missing : dict
        Same structure as the dict returned by generate_curves(), with NaN
        at missing positions in "linear" and "quadratic".
    cluster_labels : ndarray
        Integer cluster assignment per curve, ordered linear-first then
        quadratic (matching the stacking order used when fitting k-means).
    max_iter : int
        Number of MICE imputation rounds (default: 10).
    n_nearest_features : int or None
        Number of nearest features (columns) to use per imputation round.
        Defaults to 10 to keep memory usage tractable for large T.  Set to
        None to use all features (may cause MemoryError when T > ~500).
    initial_strategy : str
        Strategy for the initial fill before chained equations begin.
        One of "mean", "median", "most_frequent", or "constant"
        (default: "mean").
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict with the same structure as curves_missing (minus "missing_mask"),
    with NaNs replaced by MICE-imputed values.
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    n_linear = curves_missing["n_linear"]
    linear = curves_missing["linear"]
    quadratic = curves_missing["quadratic"]

    all_curves = np.vstack([linear, quadratic])
    result_all = all_curves.copy()

    def _fit_cluster(k):
        idx = np.where(cluster_labels == k)[0]
        imputer = IterativeImputer(
            max_iter=max_iter,
            n_nearest_features=n_nearest_features,
            initial_strategy=initial_strategy,
            random_state=seed,
        )
        return idx, imputer.fit_transform(all_curves[idx])

    unique_k = np.unique(cluster_labels)
    cluster_results = Parallel(n_jobs=min(len(unique_k), 4), backend="loky")(
        delayed(_fit_cluster)(k) for k in unique_k
    )
    for idx, imputed_block in cluster_results:
        result_all[idx] = imputed_block

    return {
        **{k: v for k, v in curves_missing.items()
           if k not in ("linear", "quadratic", "missing_mask")},
        "linear":    result_all[:n_linear],
        "quadratic": result_all[n_linear:],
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


def graph_residuals(curves, curves_missing, curves_imputed):
    """
    Plot residuals (ground truth − imputed) at imputed positions.

    Produces a two-row figure (one per group).  Each row contains:
      - Left: scatter of residuals vs. time index.
      - Right: histogram of residual values.

    Parameters
    ----------
    curves : dict
        Original complete curves (ground truth), as returned by generate_curves().
    curves_missing : dict
        Curves with NaN at missing positions, as returned by bernoulli_removal().
        Used to identify which positions were imputed.
    curves_imputed : dict
        Output of an lg_*_impute function.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    groups = ("linear", "quadratic")
    fig, axes = plt.subplots(len(groups), 2, figsize=(14, 5 * len(groups)),
                             constrained_layout=True)

    for row, group in enumerate(groups):
        mask = np.isnan(curves_missing[group])
        residuals = curves[group][mask] - curves_imputed[group][mask]
        # Time indices of the imputed positions
        _, time_idx = np.where(mask)

        # --- Scatter: residual vs time index ---
        ax_scatter = axes[row, 0]
        ax_scatter.scatter(time_idx, residuals, alpha=0.3, s=6, edgecolors="none")
        ax_scatter.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax_scatter.set_xlabel("Time index")
        ax_scatter.set_ylabel("Residual (true − imputed)")
        ax_scatter.set_title(f"{group.capitalize()} — residuals vs time")

        # --- Histogram ---
        ax_hist = axes[row, 1]
        ax_hist.hist(residuals, bins=50, edgecolor="white", alpha=0.8)
        ax_hist.axvline(0, color="gray", linewidth=0.8, linestyle="--")
        ax_hist.set_xlabel("Residual (true − imputed)")
        ax_hist.set_ylabel("Count")
        mse = np.mean(residuals ** 2)
        ax_hist.set_title(f"{group.capitalize()} — distribution  (MSE={mse:.4f})")

    return fig
