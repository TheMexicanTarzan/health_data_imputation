"""Cluster tendency and stability of the latent glycaemic phenotypes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from scipy.stats import gaussian_kde
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _looks_compositional(raw_arr: np.ndarray, atol: float = 1e-6) -> bool:
    """True if every row sums to the same constant."""
    row_sums = raw_arr.sum(axis=1)
    return bool(np.allclose(row_sums, row_sums[0], atol=atol))


def _prepare_matrix(X) -> tuple[np.ndarray, pd.Index]:
    """Coerce to ndarray and z-score every column."""
    if isinstance(X, pd.DataFrame):
        index = X.index
        arr = X.to_numpy(dtype=float)
    else:
        arr = np.asarray(X, dtype=float)
        index = pd.RangeIndex(len(arr))
    return StandardScaler().fit_transform(arr), index


def _fit_predict_model(algorithm: str, k: int, random_state: int):
    """An unfitted k-means or Gaussian mixture."""
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=random_state)
    if algorithm == "gmm":
        return GaussianMixture(
            n_components=k, covariance_type="diag",
            n_init=5, random_state=random_state,
        )
    raise ValueError(f"algorithm must be 'kmeans' or 'gmm', got {algorithm!r}")


def hopkins_statistic(
    X, sample_frac: float = 0.1, n_iter: int = 200, random_state: int | None = None,
) -> np.ndarray:
    """Repeated Hopkins statistic draws."""
    X, _ = _prepare_matrix(X)
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    m = max(1, round(sample_frac * n))
    mins, maxs = X.min(axis=0), X.max(axis=0)
    nn = NearestNeighbors(n_neighbors=2).fit(X)

    values = np.empty(n_iter)
    for it in range(n_iter):
        real_idx = rng.choice(n, size=m, replace=False)
        real_dist, _ = nn.kneighbors(X[real_idx], n_neighbors=2)
        w = real_dist[:, 1]  # column 0 is distance-to-self (0)

        synth = rng.uniform(mins, maxs, size=(m, d))
        synth_dist, _ = nn.kneighbors(synth, n_neighbors=1)
        u = synth_dist[:, 0]

        values[it] = u.sum() / (u.sum() + w.sum())
    return values


def gap_statistic(
    X, k_max: int = 6, n_refs: int = 20, random_state: int | None = None,
) -> pd.DataFrame:
    """Tibshirani/Walther/Hastie gap statistic, PCA-aligned uniform reference."""
    X, _ = _prepare_matrix(X)
    rng = np.random.default_rng(random_state)
    n, d = X.shape

    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    X_rot = Xc @ Vt.T
    rot_mins, rot_maxs = X_rot.min(axis=0), X_rot.max(axis=0)

    def _log_wk(Z, k, seed):
        return np.log(KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Z).inertia_)

    ks = list(range(1, k_max + 1))
    log_wk = np.array([_log_wk(X, k, random_state) for k in ks])

    ref_log_wk = np.empty((n_refs, len(ks)))
    for b in range(n_refs):
        Z_rot = rng.uniform(rot_mins, rot_maxs, size=(n, d))
        Z = Z_rot @ Vt + X.mean(axis=0)
        seed = int(rng.integers(1_000_000_000))
        for j, k in enumerate(ks):
            ref_log_wk[b, j] = _log_wk(Z, k, seed)

    ref_mean = ref_log_wk.mean(axis=0)
    sd_k = ref_log_wk.std(axis=0, ddof=0)
    se_k = sd_k * np.sqrt(1 + 1 / n_refs)
    gap = ref_mean - log_wk

    select_k = None
    for i in range(len(ks) - 1):
        if gap[i] >= gap[i + 1] - se_k[i + 1]:
            select_k = ks[i]
            break
    fallback = select_k is None
    if fallback:
        select_k = ks[int(np.argmax(gap))]

    df = pd.DataFrame({
        "log_W_k": log_wk, "log_W_k_ref_mean": ref_mean,
        "gap": gap, "gap_se": se_k,
    }, index=pd.Index(ks, name="k"))
    df["select_k"] = df.index == select_k
    df.attrs["select_k_is_fallback"] = fallback
    return df


def _kde_n_modes(x: np.ndarray, bw_factor: float, grid_size: int = 512) -> int:
    """Number of interior local maxima of a Gaussian kernel density estimate."""
    kde = gaussian_kde(x, bw_method=bw_factor)
    std = x.std(ddof=1)
    pad = 3 * bw_factor * std
    grid = np.linspace(x.min() - pad, x.max() + pad, grid_size)
    density = kde(grid)
    is_peak = (density[1:-1] > density[:-2]) & (density[1:-1] > density[2:])
    return int(is_peak.sum())


def _find_critical_bw_factor(
    x: np.ndarray, target_modes: int = 1, lo: float = 1e-3, hi: float = 5.0, n_steps: int = 60,
) -> float:
    """Smallest bw_factor (geometric search) giving <= target_modes modes."""
    for f in np.geomspace(lo, hi, n_steps):
        if _kde_n_modes(x, f) <= target_modes:
            return float(f)
    return hi  # never reached target_modes even at the widest factor tried


def kde_multimodality_test(
    x, n_bootstrap: int = 200, random_state: int | None = None,
) -> dict:
    """Silverman's critical-bandwidth test for multimodality."""
    rng = np.random.default_rng(random_state)
    x = np.asarray(x, dtype=float)
    n = x.size
    std_x = x.std(ddof=1)

    scott_factor = n ** (-1.0 / 5.0)
    observed_modes = _kde_n_modes(x, scott_factor)

    h1 = _find_critical_bw_factor(x, target_modes=1)
    bandwidth_abs = h1 * std_x
    correction = np.sqrt(1 + h1 ** 2)

    boot_ge2 = 0
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        x_boot = x[idx] + rng.standard_normal(n) * bandwidth_abs
        x_boot = x_boot.mean() + (x_boot - x_boot.mean()) / correction
        if _kde_n_modes(x_boot, h1) >= 2:
            boot_ge2 += 1
    p_value = boot_ge2 / n_bootstrap

    verdict = "multimodal" if (observed_modes >= 2 and p_value < 0.05) else "unimodal / inconclusive"
    return {
        "observed_modes": observed_modes, "critical_bw_factor": h1,
        "p_value": p_value, "verdict": verdict,
    }


def permutation_clusterability_test(
    X, k: int = 2, n_permutations: int = 200, random_state: int | None = None,
) -> dict:
    """Feature-wise-permutation null test for cluster tendency."""
    raw = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    compositional_warning = _looks_compositional(raw)

    X, _ = _prepare_matrix(X)
    rng = np.random.default_rng(random_state)
    n, d = X.shape

    def _silhouette(Z, seed):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
        if len(set(labels)) < 2:
            return -1.0
        return silhouette_score(Z, labels)

    observed = _silhouette(X, random_state)

    null_scores = np.empty(n_permutations)
    for i in range(n_permutations):
        Z = X.copy()
        for col in range(d):
            Z[:, col] = rng.permutation(Z[:, col])
        null_scores[i] = _silhouette(Z, int(rng.integers(1_000_000_000)))

    p_value = float(np.mean(null_scores >= observed))
    return {
        "k": k, "observed_silhouette": observed, "null_scores": null_scores,
        "p_value": p_value, "compositional_warning": compositional_warning,
    }


def clusterability_report(
    X, name: str, k_max: int = 6,
    hopkins_iter: int = 200, gap_refs: int = 20, perm_iter: int = 200,
    random_state: int = 42,
) -> dict:
    """Tendency tests on one feature matrix."""
    Xs, index = _prepare_matrix(X)
    n, d = Xs.shape

    hopkins = hopkins_statistic(Xs, n_iter=hopkins_iter, random_state=random_state)
    hopkins_summary = {
        "mean": float(hopkins.mean()), "median": float(np.median(hopkins)),
        "p05": float(np.percentile(hopkins, 5)), "p95": float(np.percentile(hopkins, 95)),
        "threshold": "~0.5 = no cluster tendency; >0.75 suggestive of clusters; <0.25 anti-clustered/regular",
    }

    gap = gap_statistic(Xs, k_max=k_max, n_refs=gap_refs, random_state=random_state)
    gap_k = int(gap.index[gap["select_k"]][0])

    pca = np.linalg.svd(Xs - Xs.mean(axis=0), full_matrices=False)
    pcs = (Xs - Xs.mean(axis=0)) @ pca[2].T
    dip_pc1 = kde_multimodality_test(pcs[:, 0], random_state=random_state)
    dip_pc2 = kde_multimodality_test(pcs[:, 1], random_state=random_state)

    perm_k = gap_k if gap_k >= 2 else 2
    permutation = permutation_clusterability_test(
        X, k=perm_k, n_permutations=perm_iter, random_state=random_state
    )

    votes_for_structure = sum([
        hopkins_summary["mean"] > 0.75,
        gap_k > 1,
        dip_pc1["verdict"] == "multimodal" or dip_pc2["verdict"] == "multimodal",
        permutation["p_value"] < 0.05 and not permutation["compositional_warning"],
    ])
    verdict = (
        f"{votes_for_structure}/4 tests favor real cluster structure "
        f"(Hopkins mean={hopkins_summary['mean']:.2f}, gap-selected k={gap_k}, "
        f"PC1/PC2 modes={dip_pc1['observed_modes']}/{dip_pc2['observed_modes']}, "
        f"permutation p={permutation['p_value']:.3f}"
        f"{' [COMPOSITIONAL DATA -- this p-value is unreliable, see permutation_clusterability_test docstring]' if permutation['compositional_warning'] else ''})"
    )

    return {
        "name": name, "n": n, "d": d,
        "hopkins": hopkins, "hopkins_summary": hopkins_summary,
        "gap": gap, "gap_k": gap_k,
        "dip_pc1": dip_pc1, "dip_pc2": dip_pc2,
        "permutation": permutation, "verdict": verdict,
    }


def fit_candidate_clusterings(
    X, k_range=range(2, 7), random_state: int = 42,
) -> dict:
    """Fits across several k, and HDBSCAN, as exploratory diagnostics."""
    Xs, _ = _prepare_matrix(X)
    ks = list(k_range)

    inertias = [KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(Xs).inertia_ for k in ks]
    kmeans_inertia = pd.DataFrame({"inertia": inertias}, index=pd.Index(ks, name="k"))

    bics = [
        GaussianMixture(n_components=k, covariance_type="diag", n_init=5,
                         random_state=random_state).fit(Xs).bic(Xs)
        for k in ks
    ]
    gmm_bic = pd.DataFrame({"bic": bics}, index=pd.Index(ks, name="k"))
    gmm_best_k = int(gmm_bic["bic"].idxmin())

    min_cluster_size = 3
    hdbscan_labels = HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(Xs)
    hdbscan_n_clusters = int(len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0))

    return {
        "kmeans_inertia": kmeans_inertia, "gmm_bic": gmm_bic, "gmm_best_k": gmm_best_k,
        "hdbscan_labels": hdbscan_labels, "hdbscan_n_clusters": hdbscan_n_clusters,
        "hdbscan_min_cluster_size": min_cluster_size,
    }


def bootstrap_cluster_stability(
    X, k: int, n_bootstrap: int = 300, algorithm: str = "kmeans", random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """clusterboot-style bootstrap stability (Jaccard)."""
    Xs, _ = _prepare_matrix(X)
    rng = np.random.default_rng(random_state)
    n = Xs.shape[0]

    ref_model = _fit_predict_model(algorithm, k, random_state)
    ref_labels = ref_model.fit_predict(Xs)

    jaccard_records: dict[int, list[float]] = {c: [] for c in range(k)}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_model = _fit_predict_model(algorithm, k, int(rng.integers(1_000_000_000)))
        boot_model.fit(Xs[idx])
        boot_labels_full = boot_model.predict(Xs)

        jmat = np.zeros((k, k))
        for r in range(k):
            ref_mask = ref_labels == r
            for c in range(k):
                boot_mask = boot_labels_full == c
                inter = np.sum(ref_mask & boot_mask)
                union = np.sum(ref_mask | boot_mask)
                jmat[r, c] = inter / union if union > 0 else 0.0

        row_ind, col_ind = linear_sum_assignment(-jmat)
        for r, c in zip(row_ind, col_ind):
            jaccard_records[r].append(jmat[r, c])

    rows = []
    for c in range(k):
        vals = np.array(jaccard_records[c])
        mean_j = float(vals.mean()) if len(vals) else np.nan
        verdict = "stable" if mean_j > 0.75 else "borderline" if mean_j > 0.6 else "unstable (dissolved)"
        rows.append({
            "cluster": c, "size": int(np.sum(ref_labels == c)),
            "mean_jaccard": mean_j,
            "pct_bootstraps_jaccard_gt_0.5": float(np.mean(vals > 0.5)) if len(vals) else np.nan,
            "verdict": verdict,
        })
    return pd.DataFrame(rows).set_index("cluster"), ref_labels


def consensus_clustering(
    X, k: int, n_resamples: int = 200, subsample_frac: float = 0.8,
    algorithm: str = "kmeans", random_state: int = 42,
) -> dict:
    """Consensus clustering and its proportion of ambiguous clustering (PAC)."""
    Xs, index = _prepare_matrix(X)
    rng = np.random.default_rng(random_state)
    n = Xs.shape[0]
    m = max(k + 1, int(round(subsample_frac * n)))

    co_occur = np.zeros((n, n))
    co_sample = np.zeros((n, n))

    for _ in range(n_resamples):
        idx = rng.choice(n, size=m, replace=False)
        model = _fit_predict_model(algorithm, k, int(rng.integers(1_000_000_000)))
        labels = model.fit_predict(Xs[idx])

        co_sample[np.ix_(idx, idx)] += 1
        for c in range(k):
            members = idx[labels == c]
            co_occur[np.ix_(members, members)] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        consensus = np.where(co_sample > 0, co_occur / co_sample, np.nan)
    np.fill_diagonal(consensus, 1.0)

    off_diag = consensus[~np.eye(n, dtype=bool)]
    valid = off_diag[~np.isnan(off_diag)]
    pac = float(np.mean((valid > 0.1) & (valid < 0.9))) if len(valid) else np.nan

    dist = 1 - np.nan_to_num(consensus, nan=0.5)
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2  # guard against asymmetric float noise before squareform
    Z = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(Z)

    return {"consensus_matrix": consensus, "order": order, "pac": pac, "index": index}


def split_half_stability(
    X, k: int, n_splits: int = 50, algorithm: str = "kmeans", random_state: int = 42,
) -> dict:
    """Independent-subsample replication check."""
    Xs, _ = _prepare_matrix(X)
    rng = np.random.default_rng(random_state)
    n = Xs.shape[0]
    ari_scores = np.empty(n_splits)

    for i in range(n_splits):
        perm = rng.permutation(n)
        half = n // 2
        idx_a, idx_b = perm[:half], perm[half:]

        model_a = _fit_predict_model(algorithm, k, int(rng.integers(1_000_000_000)))
        model_a.fit(Xs[idx_a])
        labels_a_on_b = model_a.predict(Xs[idx_b])

        model_b = _fit_predict_model(algorithm, k, int(rng.integers(1_000_000_000)))
        labels_b_direct = model_b.fit_predict(Xs[idx_b])

        ari_scores[i] = adjusted_rand_score(labels_b_direct, labels_a_on_b)

    return {"ari_scores": ari_scores, "mean": float(ari_scores.mean()), "median": float(np.median(ari_scores))}


def cross_representation_agreement(labels_dict: dict[str, pd.Series]) -> pd.DataFrame:
    """Pairwise adjusted Rand index between partitions of different feature spaces."""
    names = list(labels_dict.keys())
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    n_common = pd.DataFrame(index=names, columns=names, dtype=int)
    for a in names:
        for b in names:
            common = labels_dict[a].index.intersection(labels_dict[b].index)
            mat.loc[a, b] = adjusted_rand_score(
                labels_dict[a].loc[common], labels_dict[b].loc[common]
            )
            n_common.loc[a, b] = len(common)
    mat.attrs["n_common"] = n_common
    return mat


def stability_report(
    X, name: str, k: int, algorithm: str = "kmeans",
    n_bootstrap: int = 300, n_consensus: int = 200, n_splits: int = 50,
    random_state: int = 42,
) -> dict:
    """Bootstrap, consensus and split-half stability at the gap-selected and BIC-selected k."""
    Xs, index = _prepare_matrix(X)
    candidates = fit_candidate_clusterings(Xs, random_state=random_state)
    bic_k = candidates["gmm_best_k"]
    ks = sorted({k, bic_k})

    by_k = {}
    for kk in ks:
        bootstrap_df, ref_labels = bootstrap_cluster_stability(
            Xs, k=kk, n_bootstrap=n_bootstrap, algorithm=algorithm, random_state=random_state
        )
        consensus = consensus_clustering(
            Xs, k=kk, n_resamples=n_consensus, algorithm=algorithm, random_state=random_state
        )
        split_half = split_half_stability(
            Xs, k=kk, n_splits=n_splits, algorithm=algorithm, random_state=random_state
        )
        n_stable = int((bootstrap_df["verdict"] == "stable").sum())
        verdict = (
            f"k={kk}: {n_stable}/{kk} clusters stable (bootstrap Jaccard>0.75); "
            f"PAC={consensus['pac']:.2f}; split-half ARI mean={split_half['mean']:.2f}"
        )
        by_k[kk] = {
            "bootstrap": bootstrap_df,
            "reference_labels": pd.Series(ref_labels, index=index, name=f"{name}_k{kk}"),
            "consensus": consensus, "split_half": split_half, "verdict": verdict,
        }

    return {
        "name": name, "candidates": candidates,
        "primary_k": k, "bic_k": bic_k, "by_k": by_k,
    }


def run_full_analysis(
    feature_spaces: dict[str, pd.DataFrame],
    k_max: int = 6,
    algorithm: str = "kmeans",
    random_state: int = 42,
) -> dict:
    """Tendency and stability for every feature space."""
    clusterability = {
        name: clusterability_report(X, name, k_max=k_max, random_state=random_state)
        for name, X in feature_spaces.items()
    }

    stability = {}
    for name, X in feature_spaces.items():
        gap_k = clusterability[name]["gap_k"]
        k = gap_k if gap_k >= 2 else 2
        stability[name] = stability_report(X, name, k=k, algorithm=algorithm, random_state=random_state)

    cross_representation_ari = cross_representation_agreement(
        {name: rep["by_k"][rep["primary_k"]]["reference_labels"] for name, rep in stability.items()}
    )

    return {
        "clusterability": clusterability,
        "stability": stability,
        "cross_representation_ari": cross_representation_ari,
    }
