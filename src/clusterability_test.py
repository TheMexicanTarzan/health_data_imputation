"""
Clusterability and cluster-stability diagnostics for a feature matrix.

Part A -- "is there real cluster structure at all?"
    hopkins_statistic, gap_statistic, kde_multimodality_test,
    permutation_clusterability_test, clusterability_report

Part B -- "if we cluster anyway, does the result replicate?"
    fit_candidate_clusterings, bootstrap_cluster_stability,
    consensus_clustering, split_half_stability,
    cross_representation_agreement, stability_report

run_full_analysis(feature_spaces, ...) runs both parts across several named
feature matrices (e.g. {"rc": X_rc, "rc_log": X_rc_log, "mc": X_mc}) and
compares them, since they're different engineering choices on the same
patients.

Every entry point accepts a DataFrame or ndarray and z-scores columns
internally (StandardScaler) before any distance- or covariance-based
computation. This matters most for mc, whose per-level columns span very
different raw scales (coarse levels can be two orders of magnitude larger
than fine ones) -- without scaling, these methods would mostly measure
whichever column happens to have the largest raw range, not genuine
multivariate structure.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _looks_compositional(raw_arr: np.ndarray, atol: float = 1e-6) -> bool:
    """True if every row sums to (approximately) the same constant, e.g.
    RC's rows summing to 1. Checked on the RAW, unscaled array -- z-scoring
    destroys a row-sum constraint regardless of whether the original data
    had one, so this must run before _prepare_matrix, not after."""
    row_sums = raw_arr.sum(axis=1)
    return bool(np.allclose(row_sums, row_sums[0], atol=atol))


def _prepare_matrix(X) -> tuple[np.ndarray, pd.Index]:
    """Coerce to ndarray and z-score every column. See module docstring."""
    if isinstance(X, pd.DataFrame):
        index = X.index
        arr = X.to_numpy(dtype=float)
    else:
        arr = np.asarray(X, dtype=float)
        index = pd.RangeIndex(len(arr))
    return StandardScaler().fit_transform(arr), index


def _fit_predict_model(algorithm: str, k: int, random_state: int):
    """A fresh, unfitted KMeans/GMM instance -- both support fit() then a
    separate predict() on new points, which the bootstrap/consensus/
    split-half functions below all rely on. HDBSCAN doesn't (it has no
    predict()), so it's excluded from those and only used, standalone, in
    fit_candidate_clusterings as an exploratory diagnostic."""
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=random_state)
    if algorithm == "gmm":
        # diag covariance: n=~200, d=8 makes full covariance's 36
        # params/component overparameterized past k~3-4.
        return GaussianMixture(
            n_components=k, covariance_type="diag",
            n_init=5, random_state=random_state,
        )
    raise ValueError(f"algorithm must be 'kmeans' or 'gmm', got {algorithm!r}")


# ---------------------------------------------------------------------------
# Part A -- clusterability testing
# ---------------------------------------------------------------------------

def hopkins_statistic(
    X, sample_frac: float = 0.1, n_iter: int = 200, random_state: int | None = None,
) -> np.ndarray:
    """
    Repeated Hopkins statistic draws.

    Each draw: samples m = round(sample_frac * n) real points from X, and
    m synthetic points uniformly at random from X's per-feature bounding
    box. u_i = nearest-neighbor distance (in X) from each synthetic point;
    w_i = nearest-neighbor distance (in X, excluding itself) from each real
    sample point. H = sum(u) / (sum(u) + sum(w)) -- the raw-distance
    variant (not distance^d) used by most practical implementations, since
    the theoretically-motivated distance^d version is numerically unstable
    once d is more than a few dimensions.

    H ~ 0.5: no cluster tendency (uniform-like). H -> 1: highly clusterable
    (real points sit much closer to their neighbors than random points
    would). H -> 0: more regularly spaced than random (anti-clustered).

    It's a stochastic statistic -- a single draw is noisy at n~200, so this
    returns an array of n_iter draws; report the distribution, not one
    value.
    """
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
    """
    Tibshirani/Walther/Hastie gap statistic, PCA-aligned uniform reference.

    For each k in 1..k_max, fits KMeans(k) on X and on n_refs synthetic
    reference datasets sampled uniformly within X's own principal-axis
    bounding box (the paper's recommended reference -- it follows X's
    actual shape/orientation, so it doesn't manufacture a spurious "gap"
    purely from X being elongated or correlated rather than clustered).

    log_W_k is log(k-means inertia); this equals the paper's
    log(sum_r D_r/(2*n_r)) exactly, since sum_i||x_i - mean_r||^2 =
    (1/2n_r)*sum_{i,j in r}||x_i-x_j||^2 is a standard identity, and the
    left side is exactly what KMeans.inertia_ reports.

    Returns a DataFrame indexed by k with "log_W_k", "log_W_k_ref_mean",
    "gap" (ref_mean - log_W_k; nontrivial cluster structure should make
    log_W_k drop faster than the reference's as k increases, i.e. a large
    positive gap), "gap_se", and "select_k" (True at the smallest k
    satisfying the paper's 1-SE rule: gap(k) >= gap(k+1) - se(k+1)). If
    that rule is never satisfied before k_max, select_k falls back to
    argmax(gap) with select_k_is_fallback=True in the attrs, since the 1-SE
    rule found no clear "stop growing k here" point within the range
    tried. select_k == 1 is itself the headline result: no k beats the
    null of no clustering.
    """
    X, _ = _prepare_matrix(X)
    rng = np.random.default_rng(random_state)
    n, d = X.shape

    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    X_rot = Xc @ Vt.T
    rot_mins, rot_maxs = X_rot.min(axis=0), X_rot.max(axis=0)

    def _log_wk(Z, k, seed):
        # n_init=5 (not the usual 10): this runs k_max*(1+n_refs) fits, and
        # the gap statistic already averages over n_refs replicates, so a
        # slightly-less-converged individual fit costs little accuracy here.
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


def plot_gap_statistic(gap_df: pd.DataFrame, name: str = "", ax=None):
    """Gap(k) with 1-SE error bars, marking the selected k.

    Draws into *ax* when one is given -- so several spaces can share a
    figure -- and returns it; otherwise it makes its own figure and shows
    it, as the notebooks call it.
    """
    own_figure = ax is None
    if own_figure:
        _, ax = plt.subplots(figsize=(5, 3.5))
    ax.errorbar(gap_df.index, gap_df["gap"], yerr=gap_df["gap_se"], marker="o", capsize=3)
    sel_k = gap_df.index[gap_df["select_k"]][0]
    ax.axvline(sel_k, color="darkorange", linestyle="--",
               label=f"selected k={sel_k}" + (" (fallback: argmax, 1-SE rule unmet)"
                                               if gap_df.attrs.get("select_k_is_fallback") else ""))
    ax.set_xlabel("k")
    ax.set_ylabel("Gap(k)")
    ax.set_title(f"Gap statistic{f' -- {name}' if name else ''}")
    ax.legend(fontsize=8)
    if own_figure:
        plt.tight_layout()
        plt.show()
    return ax


def _kde_n_modes(x: np.ndarray, bw_factor: float, grid_size: int = 512) -> int:
    """Number of interior local maxima of a Gaussian KDE. bw_factor is
    scipy's bw_method scalar (a multiple of the data's own std, not an
    absolute bandwidth)."""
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
    """
    Silverman's (1981) critical-bandwidth test for multimodality, on a 1-D
    sample. No external dip-test dependency is installed in this
    environment, so this implements the classical alternative directly:

    1. h1 = the smallest KDE bandwidth (as a factor of the data's std) that
       still yields a unimodal density -- the "critical bandwidth."
    2. Draw n_bootstrap smoothed-bootstrap samples from KDE(x, h1) (resample
       x with replacement, add N(0, h1*std) noise, then rescale back to
       x's own variance -- the noise added by smoothing at h1 would
       otherwise inflate the bootstrap sample's variance beyond x's own).
    3. Refit each bootstrap sample at the SAME h1 and count modes.

    If the data really were unimodal (which h1 is precisely calibrated to
    make true), resampling noise alone will still occasionally produce a
    spurious second mode -- p_value is how often that happens by chance.
    A small p_value means the original multimodality (visible at a
    smaller, non-inflated bandwidth than h1) probably isn't an artifact of
    KDE estimation noise.

    Returns dict: "observed_modes" (mode count at the standard Scott's-rule
    bandwidth, i.e. without artificially forcing unimodality),
    "critical_bw_factor" (h1), "p_value", "verdict".
    """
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
    """
    Feature-wise-permutation null test for cluster tendency.

    Observed statistic: silhouette score of KMeans(k) fit on X. Null:
    independently permute EACH COLUMN of X across rows (destroys
    cross-feature correlation/multivariate structure while preserving
    every feature's own marginal distribution exactly), refit, recompute.
    This is a different null construction than Hopkins/gap statistic's
    uniform-bounding-box reference -- agreement between the two is a
    stronger signal than either alone.

    p_value = fraction of null silhouette scores >= the observed one
    (one-sided: is the real multivariate structure more clustered than
    what's explainable from each feature's own marginal alone).

    CAVEAT for compositional data (e.g. RC, whose rows sum to 1): permuting
    each column independently breaks that sum-to-1 constraint in the null,
    so the null is no longer even on the same simplex as the real data --
    real data can come out looking spuriously "more clustered" than a fair
    null purely from this constraint mismatch, not from genuine structure.
    This is detected automatically (checked on the raw input, before
    scaling) and surfaced as "compositional_warning" in the result; treat
    that variant's p_value with real skepticism and prefer a log-ratio
    transform's result instead (e.g. rc_log in place of rc).
    """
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
    """
    Runs the full clusterability battery (Part A) on one feature matrix.

    Returns dict:
      "name", "n", "d"
      "hopkins" : ndarray of Hopkins draws
      "hopkins_summary" : dict (mean, median, 5th/95th pct, threshold text)
      "gap" : DataFrame from gap_statistic
      "dip_pc1", "dip_pc2" : dict from kde_multimodality_test on PCA
          components 1 and 2 of the (scaled) data
      "permutation" : dict from permutation_clusterability_test, run at
          k = the gap statistic's selected k (or 2 if that's 1, since a
          permutation test needs k >= 2 to define a silhouette score --
          this run then specifically answers "even the best k>1 split
          available isn't better than a permuted null")
      "verdict" : one-line combined summary
    """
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
    # Pass the ORIGINAL X, not the already-scaled Xs: permutation_clusterability_test
    # needs raw (unscaled) data to correctly detect a compositional (sum-to-1)
    # constraint -- z-scoring would erase that row-sum property before it gets checked.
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


# ---------------------------------------------------------------------------
# Part B -- clustering in the full space, with stability checks
# ---------------------------------------------------------------------------

def fit_candidate_clusterings(
    X, k_range=range(2, 7), random_state: int = 42,
) -> dict:
    """
    Exploratory fits across several k and two model families, plus one
    density-based pass, so a single k/algorithm isn't assumed up front.

    Returns dict:
      "kmeans_inertia" : DataFrame indexed by k, column "inertia"
      "gmm_bic" : DataFrame indexed by k, column "bic" (lower is better;
          diag covariance -- see _fit_predict_model for why)
      "gmm_best_k" : int, argmin of bic
      "hdbscan_labels" : ndarray (-1 = noise; sklearn's HDBSCAN has no
          predict(), so it's not used in the stability functions below,
          only here as a standalone diagnostic of whether density-based
          clustering finds anything at all)
      "hdbscan_n_clusters" : int, excluding the noise label
    """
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
    """
    clusterboot-style bootstrap stability (Jaccard).

    Fits a reference clustering on X. For each of n_bootstrap resamples
    (with replacement): refits on the resample, then PREDICTS labels for
    the full original X from that refit model (this is why algorithm is
    restricted to kmeans/gmm -- both support predict() on new points,
    HDBSCAN does not). Reference and bootstrap clusters are matched by
    maximum-weight bipartite matching (Hungarian algorithm) on their
    Jaccard-similarity matrix, so two bootstrap clusters can't both claim
    the same reference cluster.

    Returns (summary_df, reference_labels). summary_df is indexed by
    reference cluster id, columns "size", "mean_jaccard",
    "pct_bootstraps_jaccard_gt_0.5", "verdict" -- the standard clusterboot
    thresholds: mean_jaccard > 0.75 "stable", 0.6-0.75 "borderline",
    < 0.6 "unstable (dissolved)".
    """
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
    """
    Monti et al. (2003) consensus clustering matrix + PAC.

    For each of n_resamples draws (without replacement, subsample_frac of
    n): fits at k, and for every pair of points BOTH present in that
    resample, updates co-occurrence (same cluster) and co-sampling counts.
    consensus[i, j] = P(same cluster | both sampled) over resamples where
    both i and j happened to be included.

    Returns dict: "consensus_matrix" (n x n), "order" (leaf order from
    hierarchical clustering of 1 - consensus, for a block-diagonal
    display), "pac" (proportion of ambiguous clustering: fraction of
    off-diagonal consensus values strictly between 0.1 and 0.9 -- low PAC
    = clean bimodal consensus = stable structure; high PAC = smeared,
    ambiguous membership = don't trust this k/clustering).
    """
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


def plot_consensus_matrix(consensus_result: dict, name: str = "", ax=None):
    """Heatmap of the consensus matrix, reordered for a block-diagonal view.

    Draws into *ax* when one is given -- so several spaces can share a
    figure -- and returns it; otherwise it makes its own figure and shows
    it, as the notebooks call it.
    """
    M = consensus_result["consensus_matrix"]
    order = consensus_result["order"]
    own_figure = ax is None
    if own_figure:
        _, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(M[np.ix_(order, order)], cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"Consensus matrix{f' -- {name}' if name else ''}  "
                 f"(PAC={consensus_result['pac']:.2f})")
    ax.set_xlabel("patient (reordered)")
    ax.set_ylabel("patient (reordered)")
    ax.figure.colorbar(im, ax=ax, label="P(same cluster)")
    if own_figure:
        plt.tight_layout()
        plt.show()
    return ax


def split_half_stability(
    X, k: int, n_splits: int = 50, algorithm: str = "kmeans", random_state: int = 42,
) -> dict:
    """
    Independent-subsample replication check.

    For each split: divides X into two random halves, fits independently
    on each, and uses half A's model to PREDICT labels for half B --
    compared via Adjusted Rand Index against half B's own direct fit.
    High, consistently-high ARI across splits means the structure found on
    one subsample generalizes to an independent one; this is a different
    (and generally stricter) check than bootstrap stability, which only
    tests robustness to resampling the SAME dataset.

    Returns dict: "ari_scores" (ndarray, length n_splits), "mean", "median".
    """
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
    """
    Pairwise Adjusted Rand Index between cluster labels fit on DIFFERENT
    feature representations of the SAME patients (e.g. rc vs rc_log vs mc).

    labels_dict values must be pd.Series indexed by patient id (not bare
    arrays), since the three representations can drop different rows
    (different segments were too short to decompose) -- this aligns on
    each pair's common index before scoring rather than assuming identical
    row order.

    High ARI = cluster membership doesn't depend on which feature
    engineering choice was made (real structure). Low ARI = membership is
    representation-dependent -- grounds for skepticism, not necessarily
    fatal, but worth flagging.
    """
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
    """
    Runs the full stability battery (Part B) on one feature matrix, at k
    (the "primary" k -- typically Part A's gap-selected one) AND,
    separately, at GMM's own BIC-selected k when that differs from k.

    These two k's answer different questions and can legitimately
    disagree: the gap statistic is calibrated against a null reference
    specifically to test "is there real structure," while BIC picks
    whatever balances GMM likelihood against model complexity -- which
    tends to favor more components purely to match a non-Gaussian
    density's shape, with no requirement that the extra components
    correspond to real, separated subpopulations. Rather than just noting
    that disagreement in prose, this runs the SAME replication diagnostics
    at both k's so the notebook can show directly whether BIC's preferred
    k actually replicates better or worse.

    Returns dict: "name", "candidates" (fit_candidate_clusterings output,
    shared across both k's), "primary_k", "bic_k", "by_k" (dict mapping
    each evaluated k -- one or two entries -- to {"bootstrap": DataFrame,
    "reference_labels": pd.Series indexed like X, for use in
    cross_representation_agreement, "consensus": dict, "split_half": dict,
    "verdict": str}).
    """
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


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def run_full_analysis(
    feature_spaces: dict[str, pd.DataFrame],
    k_max: int = 6,
    algorithm: str = "kmeans",
    random_state: int = 42,
) -> dict:
    """
    Runs Part A then Part B for every feature space in feature_spaces
    (e.g. {"rc": X_rc, "rc_log": X_rc_log, "mc": X_mc}), using each space's
    own gap-statistic-selected k as Part B's primary k (falling back to
    k=2 if the gap statistic finds no evidence for k>1, purely so Part B's
    diagnostics are shown for reference -- the gap_k==1 result itself is
    already the headline finding for that space). stability_report also
    evaluates GMM's BIC-selected k when it differs from the primary one
    (see its docstring). Cross-representation agreement is computed on
    each space's primary-k clustering.

    Returns dict: "clusterability" ({name: clusterability_report}),
    "stability" ({name: stability_report}), "cross_representation_ari".
    """
    clusterability = {
        name: clusterability_report(X, name, k_max=k_max, random_state=random_state)
        for name, X in feature_spaces.items()
    }

    stability = {}
    for name, X in feature_spaces.items():
        gap_k = clusterability[name]["gap_k"]
        k = gap_k if gap_k >= 2 else 2
        stability[name] = stability_report(X, name, k=k, algorithm=algorithm, random_state=random_state)

    # Cross-representation agreement compares the "official" (gap-based)
    # clustering across spaces, not the BIC-alternative one -- consistent
    # with primary_k being the analysis's actual choice of k.
    cross_representation_ari = cross_representation_agreement(
        {name: rep["by_k"][rep["primary_k"]]["reference_labels"] for name, rep in stability.items()}
    )

    return {
        "clusterability": clusterability,
        "stability": stability,
        "cross_representation_ari": cross_representation_ari,
    }
