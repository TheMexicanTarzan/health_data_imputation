"""Temporal Wasserstein imputation of one series."""

from __future__ import annotations

import numpy as np
import ot


def _interp(y):
    x = np.arange(len(y))
    valid = ~np.isnan(y)
    return np.interp(x, x[valid], y[valid])


def _twi_single_curve(y, p=5, n1=None, reg=0.1, tol=1e-4, max_iter=100):
    """Temporal Wasserstein imputation of one series."""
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

    # Identify "mutable" windows — those containing at least one missing value.
    pre_mutable = np.array(
        [np.any(is_missing[i:i + p]) for i in range(n_pre)]
    )
    post_mutable = np.array(
        [np.any(is_missing[n1 + k:n1 + k + p]) for k in range(n_post)]
    )

    C = None  # lazily allocated on first iteration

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
