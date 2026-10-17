"""
Robustness of the imputation comparison (revision items B and C-ablation).

1. Cell-level error sums (``collect``)
   ``run_comparison`` is re-run per (dataset, masking scheme, seed) and, for
   every method, the squared error is summed per participant and per gap band
   (the bands of ``tab:routing`` / ``fig:rmse_gap``, plus "overall"). Pooled
   RMSE is sqrt(sum SSE / sum n) over participants, so these sums are all a
   participant-level bootstrap needs: a replicate reweights participants and
   recomputes the ratio. Paired differences reuse the same weights for both
   methods. ``PRIMARY_SEED`` (0) is the configuration the bootstrap tables,
   TWI and the train/test split use; the draft's own tables were run at seed 42.

2. Bootstrap tables (``bootstrap_tables``)
   B = 200 participant-level resamples (``glucometrics.DEFAULT_B``): RMSE and 95% CI per method and band;
   paired differences against ``residual_only`` and against
   ``linear_interp``; and the routing contrasts of ``tab:routing`` (hard and
   soft routing minus no routing, within each family, and the within-family
   spread).

3. Seed replication (``seed_tables``)
   The same runs at ten seeds. The seed drives the masking, the GMM, the
   chained equations and the cross-fitting folds -- everything stochastic in
   the protocol -- so the between-seed spread is the protocol's own Monte
   Carlo error, which the draft's 0.02-0.06 mg/dL rankings need to clear.

4. Participant-level train/test split (``train_test``)
   Five folds of participants, every imputer of the paper except
   interpolation (which pools nothing) and TWI. Everything estimated across
   participants is fitted on four folds and applied to the fifth: the
   residual pipeline's pooled quantities (covariate regressions, registered
   template, decay-length donor pool, cohort medians, via ``fit_index``), the
   GMM routing (scaler and mixture), the per-cluster residual experts, and
   every chained-equations fit (pooled, covariate-augmented, per cluster),
   which transforms the held-out rows. Out-of-fold RMSE is compared with the
   in-sample RMSE on the same masked cells.

5. The ablation sentence (``ablation_check``)
   Reproduces the draft's "surface plus local seed alone reaches 57.9 ... 66.4"
   against the current pipeline (see the function's docstring).

    python -m src.robustness collect --seeds 0 1 2 3 4 5 6 7 8 9
    python -m src.robustness twi --seeds 0
    python -m src.robustness traintest
    python -m src.robustness ablation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.cgm_imputation_comparison import (
    _sample_real_gap_lengths,
    _twi_single_curve_quiet,
    combine_hard_cluster,
    combine_soft_moe,
    extract_patient_window,
    extract_routing_features,
    fit_cluster_imputers,
    fit_cluster_residual_contexts,
    get_cluster_candidates,
    get_residual_candidates,
    impute_pooled,
    masked_run_length_map,
    mask_observed_fraction,
    run_comparison,
)
from src.experiment_2_pipeline import DATASET_LOADERS, _quiet
from src.feature_engineering import GAP_BANDS
from src.glucometrics import DEFAULT_B, cluster_weights, weighted_rmse_ci
from src.residual_imputation import (
    combine_local_and_model,
    make_imputer,
    prepare_residual_space,
    restore,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "output_revisions" / "robustness"
# The run whose masks are kept for TWI and the train/test split, and whose error
# sums the bootstrap tables are built from.
PRIMARY_SEED = 0
DATASETS = ("dataset_1", "dataset_2")
SCHEMES = ("bernoulli", "gap")
BAND_LABELS = [label for _, label in GAP_BANDS]
METHOD_ORDER = ["linear_interp", "twi", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
                "residual_only", "residual_hard_cluster", "residual_soft_moe"]
FAMILIES = {"MICE step": ["pooled", "hard_cluster", "soft_moe"],
            "residual pipeline": ["residual_only", "residual_hard_cluster", "residual_soft_moe"]}


# ---------------------------------------------------------------------------
# 1. Cell-level error sums
# ---------------------------------------------------------------------------

def error_sums(window: pd.DataFrame, mask: pd.DataFrame, results: dict,
               minutes_per_step: float = 5.0) -> pd.DataFrame:
    """Long frame: method, PtID, band, sse, n -- the same cells `rmse_by_gap_length` scores."""
    run_len = masked_run_length_map(mask)
    rows = []
    for name, imputed in results.items():
        common = window.index.intersection(imputed.index)
        true = window.loc[common].to_numpy(float)
        pred = imputed.loc[common, window.columns].to_numpy(float)
        m = mask.loc[common].to_numpy() & np.isfinite(pred)
        d2 = np.where(m, (true - pred) ** 2, 0.0)
        minutes = run_len.loc[common].to_numpy() * minutes_per_step
        lower = 0.0
        for upper, label in GAP_BANDS + [(np.inf, "overall")]:
            sel = m & (minutes > lower) & (minutes <= upper) if label != "overall" else m
            rows.append(pd.DataFrame({"method": name, "PtID": common, "band": label,
                                      "sse": (d2 * sel).sum(axis=1), "n": sel.sum(axis=1)}))
            if label != "overall":
                lower = upper
    out = pd.concat(rows, ignore_index=True)
    return out[out["n"] > 0]


def _load(dataset):
    with _quiet():
        df, cov = DATASET_LOADERS[dataset]()
        pool = _sample_real_gap_lengths(df)
    return df, cov, pool


def collect(seeds, datasets=DATASETS, schemes=SCHEMES) -> None:
    """Run the comparison per (dataset, scheme, seed) and write error sums; resumable."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        df, cov, pool = _load(ds)
        for seed in seeds:
            for scheme in schemes:
                path = OUT_DIR / f"sums_{ds}_{scheme}_seed{seed}.csv.gz"
                if path.exists():
                    continue
                t0 = time.perf_counter()
                with _quiet():
                    res = run_comparison(df, covariates=cov, mask_scheme=scheme, mask_frac=0.2,
                                         seed=seed, gap_length_pool=pool)
                error_sums(res["window"], res["mask"], res["results"]).to_csv(path, index=False)
                if seed == PRIMARY_SEED:
                    # TWI and the train/test split reuse these exact masks.
                    pd.to_pickle({k: res[k] for k in ("window", "window_masked", "mask",
                                                      "routing_features", "covariates")}
                                 | {"eligible": res["routing"]["hard_labels"].index,
                                    "overall_rmse": res["overall_rmse"]},
                                 OUT_DIR / f"run_{ds}_{scheme}_seed{seed}.pkl")
                print(f"  {ds} {scheme} seed {seed}: overall residual_only "
                      f"{res['overall_rmse'].loc['residual_only', 'rmse']:.3f} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
                del res
        del df


def twi(seeds=(PRIMARY_SEED,), datasets=DATASETS, schemes=SCHEMES, n_jobs: int = 3) -> None:
    """
    TWI on the stored primary-seed masks, with a bounded worker count.

    ``run_twi_on_existing`` fans out to every core, and each loky worker
    imports the full imputation stack (torch, POT); this runs the same
    per-curve routine with `n_jobs` workers so it fits in memory alongside
    the other jobs.
    """
    from joblib import Parallel, delayed

    for ds in datasets:
        for scheme in schemes:
            for seed in seeds:
                path = OUT_DIR / f"sums_{ds}_{scheme}_seed{seed}_twi.csv.gz"
                if path.exists():
                    continue
                run = pd.read_pickle(OUT_DIR / f"run_{ds}_{scheme}_seed{seed}.pkl")
                Wm = run["window_masked"].loc[run["eligible"]]
                t0 = time.perf_counter()
                out = Parallel(n_jobs=n_jobs, backend="loky")(
                    delayed(_twi_single_curve_quiet)(Wm.loc[p].to_numpy(float), p=5, n1=None,
                                                     reg=0.1, tol=1e-4, max_iter=100)
                    for p in Wm.index)
                imputed = pd.DataFrame(np.array([o[0] for o in out]), index=Wm.index,
                                       columns=Wm.columns)
                error_sums(run["window"], run["mask"], {"twi": imputed}).to_csv(path, index=False)
                print(f"  twi {ds} {scheme} seed {seed} ({time.perf_counter() - t0:.0f}s)",
                      flush=True)


def load_sums(dataset, scheme, seed, with_twi=True) -> pd.DataFrame:
    s = pd.read_csv(OUT_DIR / f"sums_{dataset}_{scheme}_seed{seed}.csv.gz")
    t = OUT_DIR / f"sums_{dataset}_{scheme}_seed{seed}_twi.csv.gz"
    if with_twi and t.exists():
        s = pd.concat([s, pd.read_csv(t)], ignore_index=True)
    return s


# ---------------------------------------------------------------------------
# 2. Bootstrap tables
# ---------------------------------------------------------------------------

def _pivot(sums: pd.DataFrame, band: str):
    sub = sums[sums["band"] == band]
    sse = sub.pivot_table(index="PtID", columns="method", values="sse", aggfunc="sum")
    n = sub.pivot_table(index="PtID", columns="method", values="n", aggfunc="sum")
    return sse.fillna(0.0), n.fillna(0.0)


def bootstrap_tables(dataset, scheme, seed=PRIMARY_SEED, B=DEFAULT_B, boot_seed=0) -> dict:
    """RMSE, paired differences and routing contrasts with participant-bootstrap CIs."""
    sums = load_sums(dataset, scheme, seed)
    pts = np.sort(sums["PtID"].unique())
    W = cluster_weights(len(pts), B=B, seed=boot_seed)
    rmse_rows, diff_rows, route_rows = [], [], []
    for band in BAND_LABELS + ["overall"]:
        sse, n = _pivot(sums, band)
        if sse.empty:
            continue
        sse, n = sse.reindex(pts).fillna(0.0), n.reindex(pts).fillna(0.0)
        methods = [m for m in METHOD_ORDER if m in sse.columns]
        for m in methods:
            r = weighted_rmse_ci(sse[m].to_numpy(), n[m].to_numpy(), W)
            rmse_rows.append({"band": band, "method": m, **r, "cells": int(n[m].sum())})
        for ref in ("residual_only", "linear_interp"):
            for m in methods:
                if m == ref:
                    continue
                # Paired on cells both methods scored (identical in residual space).
                both = np.minimum(n[m], n[ref]).to_numpy()
                r = weighted_rmse_ci(sse[m].to_numpy(), both, W, sse_ref=sse[ref].to_numpy())
                diff_rows.append({"band": band, "method": m, "minus": ref, **r})
        for fam, (none, hard, soft) in FAMILIES.items():
            cnt = n[none].to_numpy()
            boots = {}
            for m in (none, hard, soft):
                with np.errstate(invalid="ignore", divide="ignore"):
                    boots[m] = np.sqrt((W @ sse[m].to_numpy()) / (W @ cnt))
            est = {m: np.sqrt(sse[m].sum() / cnt.sum()) for m in (none, hard, soft)}
            for lab, m in (("hard - none", hard), ("soft - none", soft)):
                b = boots[m] - boots[none]
                route_rows.append({"band": band, "family": fam, "contrast": lab,
                                   "estimate": est[m] - est[none],
                                   "ci_low": np.nanquantile(b, 0.025),
                                   "ci_high": np.nanquantile(b, 0.975)})
            spread_b = np.nanmax(np.vstack(list(boots.values())), 0) - \
                np.nanmin(np.vstack(list(boots.values())), 0)
            route_rows.append({"band": band, "family": fam, "contrast": "spread (max - min)",
                               "estimate": max(est.values()) - min(est.values()),
                               "ci_low": np.nanquantile(spread_b, 0.025),
                               "ci_high": np.nanquantile(spread_b, 0.975)})
    meta = {"dataset": dataset, "scheme": scheme, "seed": seed, "B": B,
            "n_participants": int(len(pts))}
    return {"rmse": pd.DataFrame(rmse_rows), "diff": pd.DataFrame(diff_rows),
            "routing": pd.DataFrame(route_rows), "meta": meta}


# ---------------------------------------------------------------------------
# 3. Seed replication
# ---------------------------------------------------------------------------

def seed_tables(dataset, scheme, seeds) -> dict:
    """Per-seed pooled RMSE per method and band, and its between-seed summary."""
    rows = []
    for s in seeds:
        p = OUT_DIR / f"sums_{dataset}_{scheme}_seed{s}.csv.gz"
        if not p.exists():
            continue
        g = pd.read_csv(p).groupby(["band", "method"])[["sse", "n"]].sum()
        g["rmse"] = np.sqrt(g["sse"] / g["n"])
        rows.append(g["rmse"].rename(s))
    per_seed = pd.concat(rows, axis=1)
    per_seed.columns.name = "seed"
    summ = pd.DataFrame({"mean": per_seed.mean(1), "sd": per_seed.std(1, ddof=1),
                         "min": per_seed.min(1), "max": per_seed.max(1),
                         "n_seeds": per_seed.notna().sum(1)})
    # Paired, per seed: every method against residual_only, and the routing contrasts.
    diffs = []
    for band in per_seed.index.get_level_values("band").unique():
        tab = per_seed.loc[band]
        for m in tab.index:
            if m == "residual_only":
                continue
            d = tab.loc[m] - tab.loc["residual_only"]
            diffs.append({"band": band, "contrast": f"{m} - residual_only", "mean": d.mean(),
                          "sd": d.std(ddof=1), "min": d.min(), "max": d.max(),
                          "n_negative": int((d < 0).sum()), "n_seeds": int(d.notna().sum())})
        for fam, (none, hard, soft) in FAMILIES.items():
            for lab, m in (("hard - none", hard), ("soft - none", soft)):
                d = tab.loc[m] - tab.loc[none]
                diffs.append({"band": band, "contrast": f"{fam}: {lab}", "mean": d.mean(),
                              "sd": d.std(ddof=1), "min": d.min(), "max": d.max(),
                              "n_negative": int((d < 0).sum()), "n_seeds": int(d.notna().sum())})
    best = per_seed.xs("overall", level="band").idxmin(axis=0).value_counts()
    return {"per_seed": per_seed, "summary": summ, "paired": pd.DataFrame(diffs),
            "best_overall_counts": best}


# ---------------------------------------------------------------------------
# 4. Participant-level train/test split
# ---------------------------------------------------------------------------

def _pooled_out_of_sample(ctx: dict, train, test, seed: int) -> pd.DataFrame:
    """Pooled MICE on the residual: fit on training rows, transform held-out rows."""
    R, S = ctx["residual"], ctx["seed"]
    usable = R.columns[R.loc[train].notna().any()]
    imp = make_imputer(random_state=seed,
                       seed_matrix=S.loc[train, usable].to_numpy(float))
    imp.fit(R.loc[train, usable])
    imp.seed_ = S.loc[test, usable].to_numpy(float)
    out = pd.DataFrame(np.nan, index=test, columns=R.columns)
    out[usable] = imp.transform(R.loc[test, usable])
    return out


def _covariate_out_of_sample(ctx: dict, cov: pd.DataFrame, train, test,
                             seed: int) -> pd.DataFrame:
    """``covariate_mice`` out of sample: [residual | covariates], fit on train."""
    R, S = ctx["residual"], ctx["seed"]
    aug = pd.concat([R, cov.reindex(R.index)], axis=1)
    seed_aug = pd.concat([S.reindex(R.index), cov.reindex(R.index)], axis=1)
    usable = aug.columns[aug.loc[train].notna().any()]
    imp = make_imputer(random_state=seed,
                       seed_matrix=seed_aug.loc[train, usable].to_numpy(float))
    imp.fit(aug.loc[train, usable])
    imp.seed_ = seed_aug.loc[test, usable].to_numpy(float)
    out = pd.DataFrame(np.nan, index=test, columns=aug.columns)
    out[usable] = imp.transform(aug.loc[test, usable])
    return out[R.columns]


def _routing_out_of_sample(features: pd.DataFrame, train, k: int, seed: int):
    """
    ``fit_gmm_routing`` with its scaler and mixture fitted on the training
    rows only, then applied to every row: (hard labels, responsibilities).
    """
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    tr = features.loc[features.index.intersection(train)].to_numpy(float)
    scaler = StandardScaler().fit(tr)
    gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=5,
                          random_state=seed).fit(scaler.transform(tr))
    X = scaler.transform(features.to_numpy(float))
    labels = pd.Series(gmm.predict(X), index=features.index, name="cluster")
    resp = pd.DataFrame(gmm.predict_proba(X), index=features.index,
                        columns=[f"resp_{c}" for c in range(k)])
    return labels, resp


OOF_METHODS = ("pooled", "hard_cluster", "soft_moe", "covariate_mice", "residual_only",
               "residual_hard_cluster", "residual_soft_moe")


def _fold_predictions(Wm, cov, dyn, train, test, seed: int, k: int = 2) -> dict:
    """Every pooling imputer, fitted on `train`, predicting `test`."""
    labels, resp = _routing_out_of_sample(dyn, train, k, seed)
    ctx = prepare_residual_space(Wm, cov, dyn, seed=seed, fit_index=train)

    def finish(residual_out):
        return restore(combine_local_and_model(residual_out, ctx), ctx).loc[test]

    out = {"residual_only": restore(ctx["seed"], ctx).loc[test],
           "pooled": finish(_pooled_out_of_sample(ctx, train, test, seed)),
           "covariate_mice": finish(_covariate_out_of_sample(ctx, cov, train, test, seed))}
    R = ctx["residual"]
    cluster_fit = fit_cluster_imputers(R.loc[train], labels.loc[train], random_state=seed,
                                       seed=ctx["seed"])
    cand = get_cluster_candidates(R.loc[test], cluster_fit)
    out["hard_cluster"] = finish(combine_hard_cluster(cand, labels.loc[test]))
    out["soft_moe"] = finish(combine_soft_moe(cand, resp.loc[test]))
    experts = fit_cluster_residual_contexts(Wm, cov, dyn, labels.loc[train], seed=seed)
    rcand = {c: v.loc[test] for c, v in get_residual_candidates(experts).items()}
    out["residual_hard_cluster"] = combine_hard_cluster(rcand, labels.loc[test])
    out["residual_soft_moe"] = combine_soft_moe(rcand, resp.loc[test])
    return out


def train_test(datasets=DATASETS, schemes=SCHEMES, n_folds: int = 5,
               seed: int = PRIMARY_SEED) -> pd.DataFrame:
    """Out-of-fold sums for every pooling imputer, on the primary-seed masks."""
    rows = []
    for ds in datasets:
        for scheme in schemes:
            run = pd.read_pickle(OUT_DIR / f"run_{ds}_{scheme}_seed{seed}.pkl")
            idx = run["eligible"]
            Wm = run["window_masked"].loc[idx]
            cov, dyn = run["covariates"].reindex(idx), run["routing_features"].loc[idx]
            rng = np.random.default_rng(seed)
            fold = pd.Series(rng.permutation(np.arange(len(idx)) % n_folds), index=idx)
            preds = {m: [] for m in OOF_METHODS}
            t0 = time.perf_counter()
            for f in range(n_folds):
                train, test = idx[fold.to_numpy() != f], idx[fold.to_numpy() == f]
                with _quiet():
                    fp = _fold_predictions(Wm, cov, dyn, train, test, seed)
                for m in OOF_METHODS:
                    preds[m].append(fp[m])
            oof = {f"{m} (out-of-fold)": pd.concat(v).reindex(idx) for m, v in preds.items()}
            s = error_sums(run["window"], run["mask"], oof).assign(dataset=ds, scheme=scheme)
            rows.append(s)
            print(f"  train/test {ds} {scheme} ({time.perf_counter() - t0:.0f}s)", flush=True)
    out = pd.concat(rows, ignore_index=True)
    for ds, g in out.groupby("dataset"):
        g.to_csv(OUT_DIR / f"traintest_sums_{ds}.csv.gz", index=False)
    return out


# ---------------------------------------------------------------------------
# 5. The ablation sentence
# ---------------------------------------------------------------------------

def _nearest_distance_seed(residual: pd.DataFrame, L: np.ndarray) -> pd.DataFrame:
    """
    The seed as ``build_residual_seed``'s docstring still describes it:
    seed(i, t) = exp(-d(i, t) / L_i) * interp_i(t), with d the distance to the
    *nearest* observed cell and interp_i linear interpolation of the residual
    (flat beyond the record's ends). `_local_blup` replaced this with the
    two-anchor predictor; this reconstructs the earlier form for comparison.
    """
    R = residual.to_numpy(float)
    x = np.arange(R.shape[1])
    out = np.zeros_like(R)
    for i in range(len(R)):
        ok = np.isfinite(R[i])
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        interp = np.interp(x, idx, R[i, ok])
        pos = np.searchsorted(idx, x)
        left = np.where(pos > 0, x - idx[np.clip(pos - 1, 0, len(idx) - 1)], np.inf)
        right = np.where(pos < len(idx), idx[np.clip(pos, 0, len(idx) - 1)] - x, np.inf)
        d = np.minimum(left, right)
        out[i] = np.where(ok, R[i], np.exp(-d / L[i]) * interp)
    return pd.DataFrame(out, index=residual.index, columns=residual.columns)


def ablation_check(seed: int = PRIMARY_SEED) -> pd.DataFrame:
    """
    Dataset 1, both schemes, one seed: the four quantities the ablation
    paragraph quotes, under the current code and under the nearest-distance
    seed the docstrings still describe.

    - surface + seed alone, current two-anchor seed (= ``residual_only``)
    - surface + seed alone, nearest-distance seed
    - pooled MICE on the residual, *ungated* (no ``combine_local_and_model``),
      initialised from each seed
    - pooled MICE on the residual, gated (= the paper's ``pooled``)
    """
    df, cov, pool = _load("dataset_1")
    rows = []
    for scheme in SCHEMES:
        with _quiet():
            window = extract_patient_window(df, n_days=7)
            wm, mask = mask_observed_fraction(window, frac=0.2, scheme=scheme, seed=seed,
                                              gap_length_pool=pool)
            dyn = extract_routing_features(wm)
            wmr = wm.loc[dyn.index]
            ctx = prepare_residual_space(wmr, cov.reindex(wmr.index), dyn, seed=seed)
        L = ctx["seed_parts"]["decay_length"].to_numpy(float)
        old_seed = _nearest_distance_seed(ctx["residual"], L)
        with _quiet():
            mice_new = impute_pooled(ctx["residual"], seed=ctx["seed"], random_state=seed)
            mice_old = impute_pooled(ctx["residual"], seed=old_seed, random_state=seed)
        cand = {
            "surface + two-anchor seed (residual_only)": restore(ctx["seed"], ctx),
            "surface + nearest-distance seed": restore(old_seed, ctx),
            "ungated MICE on two-anchor seed": restore(mice_new, ctx),
            "ungated MICE on nearest-distance seed": restore(mice_old, ctx),
            "gated MICE on two-anchor seed (pooled)":
                restore(combine_local_and_model(mice_new, ctx), ctx),
        }
        s = error_sums(window, mask, cand)
        o = s[s["band"] == "overall"].groupby("method")[["sse", "n"]].sum()
        for m, r in o.iterrows():
            rows.append({"scheme": scheme, "variant": m, "rmse": float(np.sqrt(r.sse / r.n)),
                         "cells": int(r.n)})
    out = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / "ablation_check.csv", index=False)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Robustness of the imputation comparison")
    p.add_argument("task", choices=("collect", "twi", "traintest", "ablation"))
    p.add_argument("--seeds", type=int, nargs="+", default=[PRIMARY_SEED])
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--n-jobs", type=int, default=3)
    a = p.parse_args(argv)
    if a.task == "collect":
        collect(a.seeds, a.datasets)
    elif a.task == "twi":
        twi(a.seeds, a.datasets, n_jobs=a.n_jobs)
    elif a.task == "traintest":
        print(train_test(a.datasets).groupby(["dataset", "scheme", "method", "band"])[["sse", "n"]]
              .sum().pipe(lambda g: np.sqrt(g["sse"] / g["n"])).unstack("band")["overall"])
    else:
        print(ablation_check())


if __name__ == "__main__":
    main()
