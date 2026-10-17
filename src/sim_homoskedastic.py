"""
Homoskedastic simulation sweep for the full ``tab:sim_homo`` table, and the
k-means figure on Haar level-means features (formerly ``fig:kmeans_1``).

The heteroskedastic sweep lives in :mod:`src.experiment_1_pipeline`; this is its
homoskedastic sibling, reusing that module's data preparation, naive-MICE
baseline and LG-MICE so the two tables are produced by the same code path.

What is swept
-------------
sigma in {0.1, ..., 1.0} x Haar DWT level J in {4, ..., 10}, with
n = 40,000 curves (20,000 per group), T = 1440, MCAR removal p = 0.2 and
seed 0 (``run_pipeline`` defaults to 42; the draft's tables used 42).  For each sigma the
cluster-independent baselines (linear interpolation, naive MICE) are fitted
once; for each J, k-means (k = 2) runs on the level means and LG-MICE is
fitted per cluster.

One saving that changes no number: when two levels produce the *identical*
k-means partition, LG-MICE is deterministic given (data, labels, seed), so
the second fit would reproduce the first exactly.  It is fitted once and the
loss is reused; the JSON records which levels shared a fit.

Memory, not CPU, is what limits this sweep on a workstation: one 40,000 x 1440
float64 array is 460 MB and ``IterativeImputer`` holds several working copies.
``lg_mice_impute`` fits its clusters in loky workers, and its per-cluster
closure ships the full stacked matrix to each of them; :func:`_lg_mice_inprocess`
fits the same per-cluster ``IterativeImputer`` (same settings, same
``random_state``, same rows) sequentially in-process instead, which gives
identical numbers at roughly half the peak footprint.

Output
------
``output_revisions/sim_homoskedastic.json`` -- one record per (sigma, J),
written after every sigma so an interrupted run keeps what it finished.
Losses are stored as MSE (as in ``experiment_1_results.json``); the table
reports RMSE = sqrt(MSE).

Usage
-----
    python -m src.sim_homoskedastic                 # full sweep
    python -m src.sim_homoskedastic --sigmas 0.1 --levels 4 5 --n 2000   # smoke
    python -m src.sim_homoskedastic --kmeans-figure-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
REPO_ROOT = SRC.parent
# curve_generator / bernoulli_removal are imported by bare name, as
# experiment_1_pipeline does.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pywt  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from bernoulli_removal import bernoulli_removal  # noqa: E402
from curve_generator import generate_curves  # noqa: E402

OUT_DIR = REPO_ROOT / "output_revisions"


# ---------------------------------------------------------------------------
# Light mirrors of experiment_1_pipeline / imputation / feature_engineering.
#
# Those three modules import hyperimpute (torch), POT and umap (tensorflow) at
# top level: several hundred MB of commit charge before any data exists, which
# this sweep cannot spare. The helpers below are line-for-line equivalents of
# the originals named in each docstring; `check_mirrors` asserts they agree.
# ---------------------------------------------------------------------------

def _interp_curve(y: np.ndarray) -> np.ndarray:
    """experiment_1_pipeline._interp_curve."""
    x = np.arange(len(y))
    valid = ~np.isnan(y)
    return np.interp(x, x[valid], y[valid])


def _prepare_data(noise_std, *, n=100, bernoulli_p=0.2, seed=0,
                  heteroscedastic=False, sine=False):
    """experiment_1_pipeline._prepare_data."""
    curves = generate_curves(n=n, noise_std=noise_std, seed=seed,
                             heteroscedastic=heteroscedastic, sine=sine)
    curves_missing = bernoulli_removal(curves, p=bernoulli_p, seed=seed)
    curves_interp = {
        **curves_missing,
        "linear": np.array([_interp_curve(r) for r in curves_missing["linear"]]),
        "quadratic": np.array([_interp_curve(r) for r in curves_missing["quadratic"]]),
    }
    return curves, curves_missing, curves_interp


def _dwt_curves(arr, wavelet="haar", level=8):
    """experiment_1_pipeline._dwt_curves."""
    return [pywt.wavedec(row.copy(), wavelet, level=level) for row in arr]


def mean_coefficient(curves_dwt):
    """feature_engineering.mean_coefficient."""
    return {cls: np.array([np.array([np.mean(d) for d in coefs[1:]]) for coefs in decs])
            for cls, decs in curves_dwt.items()}


def imputation_loss(curves, curves_missing, curves_imputed):
    """imputation.imputation_loss (MSE at the removed cells, per group)."""
    out = {}
    for g in ("linear", "quadratic"):
        m = np.isnan(curves_missing[g])
        out[g] = np.mean((curves[g][m] - curves_imputed[g][m]) ** 2)
    return out


def _naive_mice_impute(curves_missing, *, max_iter=5, n_nearest_features=10, seed=None):
    """experiment_1_pipeline._naive_mice_impute."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    n_linear = curves_missing["n_linear"]
    imputed = IterativeImputer(
        max_iter=max_iter, n_nearest_features=n_nearest_features,
        initial_strategy="mean", random_state=seed,
    ).fit_transform(np.vstack([curves_missing["linear"], curves_missing["quadratic"]]))
    return {"linear": imputed[:n_linear], "quadratic": imputed[n_linear:]}


def check_mirrors(n: int = 400, sigma: float = 0.3, seed: int = 0) -> dict:
    """Max absolute difference between each mirror and its original, on a small run."""
    import experiment_1_pipeline as e1
    import feature_engineering as fe
    import imputation as imp

    c, cm, ci = _prepare_data(sigma, n=n, seed=seed)
    c0, cm0, ci0 = e1._prepare_data(sigma, n=n, seed=seed)
    d = {"prepare_data": max(np.abs(ci[g] - ci0[g]).max() for g in ("linear", "quadratic"))}
    dw = {g: _dwt_curves(ci[g], level=6) for g in ("linear", "quadratic")}
    tr = {g: [x[:6] for x in v] for g, v in dw.items()}
    d["mean_coefficient"] = max(np.abs(mean_coefficient(tr)[g] - fe.mean_coefficient(tr)[g]).max()
                                for g in ("linear", "quadratic"))
    nm, nm0 = _naive_mice_impute(cm, seed=seed), e1._naive_mice_impute(cm, seed=seed)
    d["naive_mice"] = max(np.abs(nm[g] - nm0[g]).max() for g in ("linear", "quadratic"))
    X = np.vstack([mean_coefficient(tr)["linear"], mean_coefficient(tr)["quadratic"]])
    lab = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(X).labels_
    lg, lg0 = _lg_mice_inprocess(cm, lab, seed), imp.lg_mice_impute(cm, lab, seed=seed, max_iter=5)
    d["lg_mice"] = max(np.abs(lg[g] - lg0[g]).max() for g in ("linear", "quadratic"))
    l, l0 = imputation_loss(c, cm, lg), imp.imputation_loss(c, cm, lg)
    d["imputation_loss"] = max(abs(l[g] - l0[g]) for g in ("linear", "quadratic"))
    return d
FIG_DIR = REPO_ROOT / "figs_rev"

SIGMAS = [round(0.1 * k, 1) for k in range(1, 11)]
LEVELS = list(range(4, 11))


def level_mean_features(curves_interp: dict, level: int, wavelet: str = "haar") -> np.ndarray:
    """Z^mc at depth `level`, exactly as ``run_pipeline`` builds it."""
    dwt = {g: _dwt_curves(curves_interp[g], wavelet=wavelet, level=level)
           for g in ("linear", "quadratic")}
    trunc = {g: [c[:level] for c in d] for g, d in dwt.items()}
    mc = mean_coefficient(trunc)
    return np.vstack([mc["linear"], mc["quadratic"]])


def _lg_mice_inprocess(curves_missing: dict, cluster_labels: np.ndarray, seed: int,
                       max_iter: int = 5, n_nearest_features: int = 10) -> dict:
    """``lg_mice_impute`` with its clusters fitted one after another, in-process."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    n_linear = curves_missing["n_linear"]
    result = np.vstack([curves_missing["linear"], curves_missing["quadratic"]])
    for k in np.unique(cluster_labels):
        idx = np.flatnonzero(cluster_labels == k)
        imputer = IterativeImputer(max_iter=max_iter, n_nearest_features=n_nearest_features,
                                   initial_strategy="mean", random_state=seed)
        result[idx] = imputer.fit_transform(result[idx])
    return {"linear": result[:n_linear], "quadratic": result[n_linear:]}


def _lg_mice_loss(curves, curves_missing, labels, seed):
    return imputation_loss(curves, curves_missing,
                           _lg_mice_inprocess(curves_missing, labels, seed))


def run_sigma(sigma: float, levels, n: int, seed: int, n_jobs: int) -> list[dict]:
    t0 = time.perf_counter()
    curves, curves_missing, curves_interp = _prepare_data(
        noise_std=sigma, n=n, bernoulli_p=0.2, seed=seed,
        heteroscedastic=False, sine=False,
    )
    truth = np.r_[np.zeros(curves["n_linear"], int), np.ones(curves["n_quadratic"], int)]
    labelings, ari = {}, {}
    for level in levels:
        X = level_mean_features(curves_interp, level)
        lab = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(X).labels_
        labelings[level] = lab
        ari[level] = float(adjusted_rand_score(truth, lab))

    # The interpolated copy is only needed for the features and its own loss;
    # release it before the chained equations allocate their working copies.
    interp_loss = imputation_loss(curves, curves_missing, curves_interp)
    del curves_interp, X
    print("  naive_mice (cluster-unaware) ...", flush=True)
    naive = _naive_mice_impute(curves_missing, seed=seed)
    naive_loss = imputation_loss(curves, curves_missing, naive)
    del naive
    ci_losses = {"linear_interp_linear": interp_loss["linear"],
                 "linear_interp_quadratic": interp_loss["quadratic"],
                 "naive_mice_linear": naive_loss["linear"],
                 "naive_mice_quadratic": naive_loss["quadratic"]}
    t_ci = time.perf_counter() - t0

    # Deduplicate identical partitions (label permutation counts as identical:
    # LG-MICE fits per cluster, so swapping names changes nothing).
    canon = {}
    for level, lab in labelings.items():
        key = (lab if lab[0] == 0 else 1 - lab).tobytes()
        canon.setdefault(key, []).append(level)
    groups = list(canon.values())
    print(f"  sigma={sigma}: {len(levels)} levels -> {len(groups)} distinct partitions "
          f"{groups}", flush=True)

    t1 = time.perf_counter()
    if n_jobs > 1:
        losses = Parallel(n_jobs=min(n_jobs, len(groups)), backend="loky")(
            delayed(_lg_mice_loss)(curves, curves_missing, labelings[g[0]], seed)
            for g in groups
        )
    else:
        losses = []
        for g in groups:
            losses.append(_lg_mice_loss(curves, curves_missing, labelings[g[0]], seed))
            print(f"    LG-MICE for levels {g} done ({time.perf_counter() - t1:.0f}s)",
                  flush=True)
    t_lg = time.perf_counter() - t1

    records = []
    for g, loss in zip(groups, losses):
        for level in g:
            records.append({
                "sigma": sigma, "level": level, "wavelet": "haar", "n": n, "seed": seed,
                "bernoulli_p": 0.2,
                **{k: float(v) for k, v in ci_losses.items() if not k.startswith("time")},
                "mice_linear": float(loss["linear"]),
                "mice_quadratic": float(loss["quadratic"]),
                "kmeans_ari": ari[level],
                "kmeans_misclassified": int(min((labelings[level] != truth).sum(),
                                                (labelings[level] == truth).sum())),
                "shared_fit_levels": g,
                "time_cluster_indep_s": round(t_ci, 1),
                "time_lg_mice_all_levels_s": round(t_lg, 1),
            })
    records.sort(key=lambda r: r["level"])
    print(f"  sigma={sigma} done in {time.perf_counter() - t0:.0f}s", flush=True)
    return records


def plot_kmeans_level_means(n: int = 100, sigma: float = 0.1, level: int = 8,
                            n_feature_levels: int = 4, seed: int = 0, path=None):
    """
    The screening-experiment clustering figure, regenerated.

    Same construction as ``experiment_1.ipynb`` section 1.4: n = 100 curves
    (50 per group), sigma = 0.1, MCAR p = 0.2 then linear interpolation, Haar
    DWT at level 8, and Z^mc = the mean of each of the first
    `n_feature_levels` coefficient arrays' detail levels.  Left panel: the
    true groups in the first two principal components; right panel: the
    k-means (k = 2) partition, with any curve it misassigns ringed.
    """
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    curves, curves_missing, curves_interp = _prepare_data(
        noise_std=sigma, n=n, bernoulli_p=0.2, seed=seed)
    dwt = {g: _dwt_curves(curves_interp[g], wavelet="haar", level=level)
           for g in ("linear", "quadratic")}
    trunc = {g: [c[:n_feature_levels] for c in d] for g, d in dwt.items()}
    mc = mean_coefficient(trunc)
    X = np.vstack([mc["linear"], mc["quadratic"]])
    truth = np.r_[np.zeros(len(mc["linear"]), int), np.ones(len(mc["quadratic"]), int)]
    lab = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X).labels_
    # Align cluster ids with the true group they mostly hold.
    if (lab == truth).mean() < 0.5:
        lab = 1 - lab
    wrong = lab != truth

    pca = PCA(n_components=2).fit(X)
    xy = pca.transform(X)
    ev = pca.explained_variance_ratio_
    colors = ["#2a78d6", "#eb6834"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True,
                             constrained_layout=True)
    for g, name in enumerate(["linear", "quadratic"]):
        m = truth == g
        axes[0].scatter(xy[m, 0], xy[m, 1], s=22, alpha=0.8, color=colors[g], label=name)
        m = lab == g
        axes[1].scatter(xy[m, 0], xy[m, 1], s=22, alpha=0.8, color=colors[g],
                        label=f"cluster {g + 1}")
    if wrong.any():
        axes[1].scatter(xy[wrong, 0], xy[wrong, 1], s=110, facecolors="none",
                        edgecolors="#0b0b0b", lw=1.3, label="misassigned")
    axes[0].set_title("true latent group", loc="left", fontsize=11)
    axes[1].set_title(f"k-means, k = 2 ({int(wrong.sum())} of {n} misassigned)",
                      loc="left", fontsize=11)
    for ax in axes:
        ax.set_xlabel(f"PC1 ({ev[0]:.1%})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel(f"PC2 ({ev[1]:.1%})")
    fig.suptitle(f"Haar level means $Z^{{mc}}$ (DWT level {level}, first "
                 f"{n_feature_levels} coefficient arrays), $\\sigma$ = {sigma}",
                 fontsize=11)
    if path is not None:
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig, {"misassigned": int(wrong.sum()), "n": n,
                 "ari": float(adjusted_rand_score(truth, lab))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sigmas", type=float, nargs="+", default=SIGMAS)
    p.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    p.add_argument("--n", type=int, default=40000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--out", type=str, default=str(OUT_DIR / "sim_homoskedastic.json"))
    p.add_argument("--kmeans-figure-only", action="store_true")
    p.add_argument("--check-mirrors", action="store_true")
    a = p.parse_args(argv)

    if a.check_mirrors:
        print(check_mirrors())
        return

    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    if a.kmeans_figure_only:
        _, info = plot_kmeans_level_means(path=FIG_DIR / "kmeans_level_means.png")
        print(info)
        return

    out = Path(a.out)
    records = json.loads(out.read_text())["results"] if out.exists() else []
    done = {(r["sigma"], r["level"]) for r in records}
    for sigma in a.sigmas:
        if all((sigma, lv) in done for lv in a.levels):
            print(f"  sigma={sigma} already in {out.name}, skipping")
            continue
        records = [r for r in records if r["sigma"] != sigma]
        records += run_sigma(sigma, a.levels, a.n, a.seed, a.n_jobs)
        out.write_text(json.dumps({"meta": {"T": 1440, "loss": "MSE"}, "results": records},
                                  indent=1))


if __name__ == "__main__":
    main()
