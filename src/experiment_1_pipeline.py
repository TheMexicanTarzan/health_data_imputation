"""
Experiment 1 Pipeline
=====================
Heteroscedastic experiment: sweeps DWT decomposition depths for two
noise profiles (linear ramp and sinusoidal) in a single run.

For each noise profile × depth level the pipeline:
  1. Generates synthetic curves (linear + quadratic latent groups)
     with heteroscedastic noise.
  2. Introduces MCAR missingness via Bernoulli removal.
  3. Linearly interpolates NaNs so DWT can operate.
  4. Computes DWT (Haar basis) and extracts mean-coefficient features.
  5. Clusters curves with K-Means (k=2).
  6. Imputes missing values with:
       - Linear interpolation (baseline)
       - MICE
  7. Computes imputation MSE at originally-missing positions.

Results are collected into a list of dicts and saved as JSON.

Usage
-----
    python -m src.experiment_1_pipeline          # both noise profiles, saves JSON
    python -m src.experiment_1_pipeline --quick   # single (level=4) smoke-test
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pywt
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from curve_generator import generate_curves
from bernoulli_removal import bernoulli_removal
from feature_engineering import mean_coefficient
from imputation import (
    imputation_loss,
    lg_mice_impute,
)
from theoretical_error import monte_carlo_theoretical_error


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _interp_curve(y: np.ndarray) -> np.ndarray:
    """Fill NaN positions via linear interpolation (mirrors notebook helper)."""
    x = np.arange(len(y))
    valid = ~np.isnan(y)
    return np.interp(x, x[valid], y[valid])


def _interpolate_curves(curves_missing: dict) -> dict:
    """Return a copy of *curves_missing* with NaNs linearly interpolated."""
    return {
        **curves_missing,
        "linear": np.array(
            [_interp_curve(row) for row in curves_missing["linear"]]
        ),
        "quadratic": np.array(
            [_interp_curve(row) for row in curves_missing["quadratic"]]
        ),
    }


def _dwt_curves(
    arr: np.ndarray, wavelet: str = "haar", level: int = 8
) -> list:
    """Apply DWT to every row of *arr*."""
    return [pywt.wavedec(row.copy(), wavelet, level=level) for row in arr]


# ---------------------------------------------------------------------------
# Core: data preparation (once per noise level)
# ---------------------------------------------------------------------------

def _prepare_data(
    noise_std: float,
    *,
    n: int = 100,
    bernoulli_p: float = 0.2,
    seed: int | None = 42,
    heteroscedastic: bool = False,
    sine: bool = False,
) -> tuple[dict, dict, dict]:
    """
    Generate curves, apply MCAR removal, and linearly interpolate.

    Returns ``(curves, curves_missing, curves_interp)``.
    """
    curves = generate_curves(
        n=n, noise_std=noise_std, seed=seed,
        heteroscedastic=heteroscedastic, sine=sine,
    )
    curves_missing = bernoulli_removal(curves, p=bernoulli_p, seed=seed)
    curves_interp = _interpolate_curves(curves_missing)
    return curves, curves_missing, curves_interp


# ---------------------------------------------------------------------------
# Core: cluster-independent imputation (once per noise profile)
# ---------------------------------------------------------------------------

def _naive_mice_impute(
    curves_missing: dict,
    *,
    max_iter: int = 5,
    n_nearest_features: int | None = 10,
    seed: int | None = None,
) -> dict:
    """
    Naive MICE: fit a **single** ``IterativeImputer`` on all curves
    (linear + quadratic stacked) without any cluster awareness.

    This serves as a baseline to quantify the value of latent-group
    discovery before imputation.
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    n_linear = curves_missing["n_linear"]
    all_curves = np.vstack(
        [curves_missing["linear"], curves_missing["quadratic"]]
    )

    imputer = IterativeImputer(
        max_iter=max_iter,
        n_nearest_features=n_nearest_features,
        initial_strategy="mean",
        random_state=seed,
    )
    imputed = imputer.fit_transform(all_curves)

    return {
        **{k: v for k, v in curves_missing.items()
           if k not in ("linear", "quadratic", "missing_mask")},
        "linear":    imputed[:n_linear],
        "quadratic": imputed[n_linear:],
    }


def _run_cluster_independent(
    curves: dict,
    curves_missing: dict,
    curves_interp: dict,
    *,
    seed: int | None = 42,
) -> tuple[dict, dict]:
    """
    Run imputation methods that do NOT depend on cluster labels.

    Currently: linear interpolation (baseline) and naive MICE.
    Returns ``(losses, methods)`` — same contract as
    ``_run_cluster_dependent``.
    """
    print("  linear_interp ...")
    t0 = time.perf_counter()
    methods = {"linear_interp": curves_interp}
    losses = {}
    loss = imputation_loss(curves, curves_missing, curves_interp)
    losses["linear_interp_linear"] = loss["linear"]
    losses["linear_interp_quadratic"] = loss["quadratic"]
    print(f"    done ({time.perf_counter() - t0:.1f}s)")

    print("  naive_mice (cluster-unaware) ...")
    t1 = time.perf_counter()
    naive_imputed = _naive_mice_impute(curves_missing, seed=seed)
    methods["naive_mice"] = naive_imputed
    loss = imputation_loss(curves, curves_missing, naive_imputed)
    losses["naive_mice_linear"] = loss["linear"]
    losses["naive_mice_quadratic"] = loss["quadratic"]
    naive_elapsed = time.perf_counter() - t1
    print(f"    done ({naive_elapsed:.1f}s)")
    losses["time_naive_mice_s"] = round(naive_elapsed, 2)

    return losses, methods


# ---------------------------------------------------------------------------
# Core: cluster-dependent imputation (once per depth level)
# ---------------------------------------------------------------------------

def _run_cluster_dependent(
    curves: dict,
    curves_missing: dict,
    curves_interp: dict,
    cluster_labels: np.ndarray,
    *,
    seed: int | None = 42,
) -> tuple[dict, dict]:
    """
    Run imputation methods that depend on cluster labels.

    Currently: MICE.
    Returns ``(losses, methods)`` where *losses* maps metric names to
    scalar MSE values and *methods* maps method names to imputed-curve
    dicts.
    """
    methods = {
        "mice": lg_mice_impute(curves_missing, cluster_labels, seed=seed,
                               max_iter=5),
    }
    losses = {}
    for method_name, imputed in methods.items():
        loss = imputation_loss(curves, curves_missing, imputed)
        losses[f"{method_name}_linear"] = loss["linear"]
        losses[f"{method_name}_quadratic"] = loss["quadratic"]
    return losses, methods


def _residual_stats(
    curves: dict,
    curves_missing: dict,
    imputed: dict,
    group: str,
    *,
    max_scatter: int = 50_000,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Compute per-time-step residual summaries for one group.

    Returns a dict with:
      - ``mean``:  mean residual per time step, shape (T,)
      - ``scatter_t``: subsampled time indices of missing positions
      - ``scatter_r``: corresponding residual values
    """
    true_arr = curves[group]
    imp_arr = imputed[group]
    mask = np.isnan(curves_missing[group])
    T = true_arr.shape[1]

    # Per-time-step mean residual
    residual_matrix = np.where(mask, true_arr - imp_arr, np.nan)
    with np.errstate(all="ignore"):
        mean_residual = np.nanmean(residual_matrix, axis=0)
    mean_residual = np.nan_to_num(mean_residual, nan=0.0)

    # Individual residuals (subsampled for the scatter plot)
    row_idx, col_idx = np.where(mask)
    residuals_all = true_arr[mask] - imp_arr[mask]
    if len(residuals_all) > max_scatter:
        if rng is None:
            rng = np.random.default_rng(0)
        idx = rng.choice(len(residuals_all), max_scatter, replace=False)
        scatter_t = col_idx[idx]
        scatter_r = residuals_all[idx]
    else:
        scatter_t = col_idx
        scatter_r = residuals_all

    return {
        "mean": mean_residual,
        "scatter_t": scatter_t,
        "scatter_r": scatter_r,
    }


# ---------------------------------------------------------------------------
# Grid runner
# ---------------------------------------------------------------------------

def run_pipeline(
    noise_modes: list[dict],
    depth_levels: list[int],
    *,
    wavelet: str = "haar",
    n: int = 40000,
    bernoulli_p: float = 0.2,
    seed: int | None = 42,
) -> list[dict]:
    """
    Sweep over ``noise_modes × depth_levels`` and return a list of result
    dicts (one per combination).

    Optimised structure
    -------------------
    - **Outer loop** (noise modes): generates data, runs cluster-independent
      methods (linear interp) **once** per noise mode.
    - **Inner loop** (depth levels): runs DWT → K-Means → cluster-dependent
      methods (MICE) per depth level.

    Parameters
    ----------
    noise_modes : list[dict]
        Each dict describes one noise configuration to run.  Expected keys:
        ``{"label": str, "heteroscedastic": bool, "sine": bool}``.
        Example::

            [
                {"label": "linear_ramp", "heteroscedastic": True, "sine": False},
                {"label": "sine",        "heteroscedastic": True, "sine": True},
            ]
    depth_levels : list[int]
        DWT decomposition depths to sweep.
    wavelet : str
        Wavelet family (default ``"haar"``).
    n : int
        Number of curves per run.
    bernoulli_p : float
        MCAR removal probability.
    seed : int or None
        Base random seed.

    Returns
    -------
    list[dict]
        One entry per grid point; each dict contains the configuration and
        the per-method / per-group MSE losses.
    """
    results: list[dict] = []

    def _run_single_depth(
        level, curves, curves_missing, curves_interp, ci_losses, ci_imputed,
        mode_meta, wavelet, seed, theoretical_error,
    ):
        """Process a single DWT depth: DWT → K-Means → MICE."""
        t0 = time.perf_counter()

        # --- Phase 1: DWT → feature extraction ---
        t_dwt = time.perf_counter()
        curves_dwt = {
            "linear": _dwt_curves(
                curves_interp["linear"], wavelet=wavelet, level=level
            ),
            "quadratic": _dwt_curves(
                curves_interp["quadratic"], wavelet=wavelet, level=level
            ),
        }
        curves_dwt_trunc = {
            cls: [coefs[:level] for coefs in decomps]
            for cls, decomps in curves_dwt.items()
        }
        rc = mean_coefficient(curves_dwt_trunc)
        X = np.vstack([rc["linear"], rc["quadratic"]])
        true_labels = np.array(
            ["linear"] * len(rc["linear"]) +
            ["quadratic"] * len(rc["quadratic"])
        )
        dwt_elapsed = time.perf_counter() - t_dwt

        # --- Phase 2: K-Means clustering ---
        t_km = time.perf_counter()
        kmeans = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(X)
        cluster_labels = kmeans.labels_
        km_elapsed = time.perf_counter() - t_km

        # --- Phase 3: Cluster-dependent imputation (MICE) ---
        t_mice = time.perf_counter()
        cd_losses, cd_imputed = _run_cluster_dependent(
            curves, curves_missing, curves_interp,
            cluster_labels, seed=seed,
        )
        mice_elapsed = time.perf_counter() - t_mice

        # --- Phase 4: Residual statistics for plotting ---
        t_resid = time.perf_counter()
        rng = np.random.default_rng(seed)
        residual_data = {}
        # Linear interpolation
        for group in ("linear", "quadratic"):
            residual_data[f"linear_interp_{group}"] = _residual_stats(
                curves, curves_missing, ci_imputed["linear_interp"],
                group, rng=rng,
            )
        # Naive MICE (cluster-unaware)
        for group in ("linear", "quadratic"):
            residual_data[f"naive_mice_{group}"] = _residual_stats(
                curves, curves_missing, ci_imputed["naive_mice"],
                group, rng=rng,
            )
        # Latent-group MICE
        for group in ("linear", "quadratic"):
            residual_data[f"mice_{group}"] = _residual_stats(
                curves, curves_missing, cd_imputed["mice"], group, rng=rng,
            )
        resid_elapsed = time.perf_counter() - t_resid

        elapsed = time.perf_counter() - t0
        return {
            "noise_mode": mode_meta["label"],
            "heteroscedastic": mode_meta["heteroscedastic"],
            "sine": mode_meta["sine"],
            "level": level,
            "wavelet": wavelet,
            "seed": seed,
            "bernoulli_p": bernoulli_p,
            **ci_losses,
            **cd_losses,
            # Per-phase compute times (seconds)
            "time_dwt_features_s": round(dwt_elapsed, 2),
            "time_kmeans_s": round(km_elapsed, 2),
            "time_mice_s": round(mice_elapsed, 2),
            "time_residual_stats_s": round(resid_elapsed, 2),
            "time_depth_total_s": round(elapsed, 2),
            # Plot data (consumed by visualisation functions, not serialised)
            "_pca_X": X,
            "_pca_true_labels": true_labels,
            "_pca_cluster_labels": cluster_labels,
            "_residuals": residual_data,
            "_theoretical_error": theoretical_error,
        }

    for mode in noise_modes:
        label = mode["label"]
        heteroscedastic = mode["heteroscedastic"]
        sine = mode["sine"]

        t_mode = time.perf_counter()
        print(f"\n{'='*60}")
        print(f"  Noise mode: {label}")
        print(f"{'='*60}")

        t_data = time.perf_counter()
        curves, curves_missing, curves_interp = _prepare_data(
            noise_std=0.0,  # ignored for heteroscedastic
            n=n, bernoulli_p=bernoulli_p, seed=seed,
            heteroscedastic=heteroscedastic, sine=sine,
        )
        data_elapsed = time.perf_counter() - t_data
        print(f"  Data ready ({data_elapsed:.1f}s)")

        print(f"  Running cluster-independent methods ...")
        t_ci = time.perf_counter()
        ci_losses, ci_imputed = _run_cluster_independent(
            curves, curves_missing, curves_interp, seed=seed,
        )
        ci_elapsed = time.perf_counter() - t_ci
        print(f"  Cluster-independent done ({ci_elapsed:.1f}s)")

        # Theoretical (irreducible) error floor for this noise mode, estimated
        # via Monte Carlo. Depends only on the noise profile, not on depth
        # level or imputation method, so it is computed once per mode.
        t_theory = time.perf_counter()
        T = curves["t"].shape[0]
        theoretical_error = monte_carlo_theoretical_error(
            T=T, heteroscedastic=heteroscedastic, sine=sine, seed=seed,
        )
        theory_elapsed = time.perf_counter() - t_theory
        print(f"  Theoretical error (MC) computed ({theory_elapsed:.1f}s)")

        # --- Inner loop: parallelize across depth levels ---
        print(f"  Running {len(depth_levels)} depth levels in parallel ...")
        t_inner = time.perf_counter()
        depth_results = Parallel(n_jobs=min(len(depth_levels), 4),
                                 backend="loky")(
            delayed(_run_single_depth)(
                level, curves, curves_missing, curves_interp,
                ci_losses, ci_imputed,
                mode, wavelet, seed, theoretical_error,
            )
            for level in depth_levels
        )
        # Sort by level to keep deterministic ordering
        depth_results.sort(key=lambda r: r["level"])
        inner_elapsed = time.perf_counter() - t_inner
        print(f"  Depth levels done ({inner_elapsed:.1f}s)")

        # Inject shared per-mode timings into each depth result
        mode_elapsed = time.perf_counter() - t_mode
        for dr in depth_results:
            dr["time_data_gen_s"] = round(data_elapsed, 2)
            dr["time_cluster_indep_s"] = round(ci_elapsed, 2)
            dr["time_theoretical_s"] = round(theory_elapsed, 2)
            dr["time_mode_total_s"] = round(mode_elapsed, 2)
        results.extend(depth_results)

        print(f"  Mode total: {mode_elapsed:.1f}s")

    return results


def _strip_plot_data(results: list[dict]) -> list[dict]:
    """Return a copy of *results* with non-serialisable plot arrays removed."""
    return [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in results
    ]


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_pca_panels(
    results: list[dict],
    output_dir: str = "output",
) -> None:
    """
    For each result entry that carries ``_pca_X`` data, produce two
    side-by-side scatter plots:

    1. **True labels** – DWT mean-coefficient features projected onto
       the first two principal components, coloured by the true latent
       group (linear / quadratic).
    2. **K-Means clusters** – same PCA coordinates, coloured by the
       K-Means cluster assignment.

    One PNG file is saved per (noise_mode, depth_level) pair.
    """
    os.makedirs(output_dir, exist_ok=True)

    for r in results:
        X = r.get("_pca_X")
        if X is None:
            continue

        true_labels = r["_pca_true_labels"]
        cluster_labels = r["_pca_cluster_labels"]
        mode = r["noise_mode"]
        level = r["level"]

        pca = PCA(n_components=2).fit(X)
        coords = pca.transform(X)
        var1 = pca.explained_variance_ratio_[0]
        var2 = pca.explained_variance_ratio_[1]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5),
                                        constrained_layout=True)
        fig.suptitle(
            f"PCA of DWT mean coefficients — {mode}, depth={level}",
            fontsize=13, fontweight="bold",
        )

        # --- Panel 1: true latent groups ---
        for cls in ["linear", "quadratic"]:
            mask = true_labels == cls
            ax1.scatter(coords[mask, 0], coords[mask, 1],
                        label=cls, alpha=0.5, s=8, edgecolors="none")
        ax1.set_xlabel(f"PC1 ({var1:.1%} variance)")
        ax1.set_ylabel(f"PC2 ({var2:.1%} variance)")
        ax1.set_title("True latent groups")
        ax1.legend()

        # --- Panel 2: K-Means clusters ---
        for k in np.unique(cluster_labels):
            mask = cluster_labels == k
            ax2.scatter(coords[mask, 0], coords[mask, 1],
                        label=f"Cluster {k}", alpha=0.5, s=8,
                        edgecolors="none")
        ax2.set_xlabel(f"PC1 ({var1:.1%} variance)")
        ax2.set_ylabel(f"PC2 ({var2:.1%} variance)")
        ax2.set_title("K-Means (k=2) clusters")
        ax2.legend()

        fig_path = os.path.join(
            output_dir, f"pca_{mode}_depth{level}.png"
        )
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"  PCA panel saved to {fig_path}")


def plot_residual_timeseries(
    results: list[dict],
    output_dir: str = "output",
) -> None:
    """
    For each result entry, produce two figures per imputation method:

    1. **Individual residuals** – scatter of subsampled (true − imputed)
       values at missing positions vs. time index.
    2. **Mean residual** – average residual per time step, plotted as a
       line with both curve groups overlaid.

    One PNG is saved per (noise_mode, depth_level) containing a
    2×2 panel (methods × plot type).
    """
    os.makedirs(output_dir, exist_ok=True)
    methods = ["linear_interp", "naive_mice", "mice"]
    method_labels = {
        "linear_interp": "Linear Interp",
        "naive_mice": "Naive MICE",
        "mice": "LG-MICE",
    }
    groups = ["linear", "quadratic"]

    for r in results:
        res_data = r.get("_residuals")
        if res_data is None:
            continue

        mode = r["noise_mode"]
        level = r["level"]
        theoretical_std = r.get("_theoretical_error", {}).get("std")

        fig, axes = plt.subplots(
            len(methods), 2,
            figsize=(16, 4.5 * len(methods)),
            constrained_layout=True,
            squeeze=False,
        )
        fig.suptitle(
            f"Imputation residuals — {mode}, depth={level}",
            fontsize=13, fontweight="bold",
        )

        for row, method in enumerate(methods):
            # --- Left: individual residual scatter ---
            ax_scatter = axes[row, 0]
            for group in groups:
                key = f"{method}_{group}"
                st = res_data[key]["scatter_t"]
                sr = res_data[key]["scatter_r"]
                ax_scatter.scatter(
                    st, sr, alpha=0.15, s=3, edgecolors="none",
                    label=group,
                )
            ax_scatter.axhline(0, color="gray", lw=0.8, ls="--")
            ax_scatter.set_xlabel("Time index")
            ax_scatter.set_ylabel("Residual (true − imputed)")
            ax_scatter.set_title(f"{method_labels[method]} — individual")
            ax_scatter.legend(markerscale=3)

            # --- Right: mean residual per time step ---
            ax_mean = axes[row, 1]
            for group in groups:
                key = f"{method}_{group}"
                mean_r = res_data[key]["mean"]
                ax_mean.plot(mean_r, label=group, alpha=0.8, lw=0.9)
            # Theoretical (irreducible) noise SD, from Monte Carlo: the mean
            # residual is expected to fluctuate within roughly this band even
            # for a perfectly unbiased imputation method.
            if theoretical_std is not None:
                ax_mean.plot(theoretical_std, color="black", lw=1.2,
                             ls=":", label="Theoretical noise SD (MC)")
                ax_mean.plot(-theoretical_std, color="black", lw=1.2, ls=":")
            ax_mean.axhline(0, color="gray", lw=0.8, ls="--")
            ax_mean.set_xlabel("Time index")
            ax_mean.set_ylabel("Mean residual")
            ax_mean.set_title(f"{method_labels[method]} — mean")
            ax_mean.legend()

        fig_path = os.path.join(
            output_dir, f"residuals_{mode}_depth{level}.png"
        )
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"  Residual timeseries saved to {fig_path}")


def plot_grid_residuals(
    results: list[dict],
    noise_modes: list[dict],
    depth_levels: list[int],
    output_dir: str = "pipeline_1output",
) -> None:
    """
    Create a panel of heatmaps showing MSE across the noise_mode × depth
    grid for every imputation method, with separate columns for the linear
    and quadratic groups.

    Layout: 2 rows (methods) × 2 columns (linear / quadratic).
    """
    methods = ["linear_interp", "naive_mice", "mice"]
    method_labels = [
        "Linear Interpolation",
        "Naive MICE",
        "LG-MICE",
    ]
    groups = ["linear", "quadratic"]
    mode_labels = [m["label"] for m in noise_modes]

    # Build a lookup: (noise_mode, level) → result dict
    lookup = {(r["noise_mode"], r["level"]): r for r in results}

    fig, axes = plt.subplots(
        len(methods), len(groups),
        figsize=(4 * len(groups) + 2, 3.2 * len(methods)),
        constrained_layout=True,
        squeeze=False,
    )
    fig.suptitle(
        "Imputation MSE — noise mode × DWT depth (Haar)",
        fontsize=14,
        fontweight="bold",
    )

    for row, (method, label) in enumerate(zip(methods, method_labels)):
        for col, group in enumerate(groups):
            key = f"{method}_{group}"
            # Build the MSE matrix: rows = noise modes, cols = depth
            grid = np.full((len(mode_labels), len(depth_levels)), np.nan)
            for i, ml in enumerate(mode_labels):
                for j, lv in enumerate(depth_levels):
                    entry = lookup.get((ml, lv))
                    if entry is not None and key in entry:
                        grid[i, j] = entry[key]

            ax = axes[row, col]
            im = ax.imshow(
                grid,
                aspect="auto",
                origin="lower",
                cmap="viridis",
            )
            ax.set_xticks(range(len(depth_levels)))
            ax.set_xticklabels(depth_levels)
            ax.set_yticks(range(len(mode_labels)))
            ax.set_yticklabels(mode_labels)
            ax.set_xlabel("DWT depth")
            ax.set_ylabel("Noise mode")
            ax.set_title(f"{label} — {group}")

            # Annotate cells with values
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    if not np.isnan(grid[i, j]):
                        ax.text(
                            j, i, f"{grid[i, j]:.3f}",
                            ha="center", va="center",
                            fontsize=6,
                            color="white" if grid[i, j] > np.nanmedian(grid) else "black",
                        )
            fig.colorbar(im, ax=ax, shrink=0.8, label="MSE")

    os.makedirs(output_dir, exist_ok=True)
    fig_path = os.path.join(output_dir, "experiment_1_residuals.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Residual panel saved to {fig_path}")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 1 pipeline: heteroscedastic noise × depth sweep."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a single (level=4) smoke-test per noise mode instead of "
        "the full depth grid.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for the results file and plot (default: output/).",
    )
    args = parser.parse_args()

    # Both heteroscedastic noise profiles in a single run
    noise_modes = [
        {"label": "linear_ramp", "heteroscedastic": True, "sine": False},
        {"label": "sine",        "heteroscedastic": True, "sine": True},
    ]

    if args.quick:
        depth_levels = [4]
    else:
        depth_levels = list(range(4, 11))

    t_pipeline = time.perf_counter()
    results = run_pipeline(noise_modes, depth_levels)
    pipeline_elapsed = time.perf_counter() - t_pipeline

    # --- Summary ---
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    for r in results:
        print(
            f"  mode={r['noise_mode']:<12s}  level={r['level']}  "
            f"interp_L={r['linear_interp_linear']:.4f}  "
            f"naive_mice_L={r['naive_mice_linear']:.4f}  "
            f"lg_mice_L={r['mice_linear']:.4f}  "
            f"depth_t={r['time_depth_total_s']:.1f}s"
        )
    print(f"\n  Pipeline wall-clock time: {pipeline_elapsed:.1f}s "
          f"({pipeline_elapsed / 60:.1f} min)")

    # --- Save JSON (strip non-serialisable plot arrays) ---
    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "experiment_1_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_strip_plot_data(results), f, indent=2)
    print(f"\nResults saved to {json_path}")

    # --- PCA scatter panels ---
    print("\nGenerating PCA panels ...")
    plot_pca_panels(results, args.output_dir)

    # --- Residual timeseries panels ---
    print("\nGenerating residual timeseries panels ...")
    plot_residual_timeseries(results, args.output_dir)

    # --- Residual heatmap panel ---
    plot_grid_residuals(results, noise_modes, depth_levels, args.output_dir)


if __name__ == "__main__":
    main()
