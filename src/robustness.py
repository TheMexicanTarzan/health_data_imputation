"""Masking seeds, TWI, participant train/test split, ablation and bootstrap tables."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.data import DATASET_LOADERS, _quiet
from src.features import GAP_BANDS
from src.imputers import (_sample_real_gap_lengths, _twi_single_curve_quiet, combine_hard_cluster,
                          combine_soft_moe, extract_patient_window, extract_routing_features,
                          fit_cluster_imputers, fit_cluster_residual_contexts,
                          get_cluster_candidates, get_residual_candidates, impute_pooled,
                          masked_run_length_map, mask_observed_fraction, run_comparison)
from src.metrics import DEFAULT_B, cluster_weights, weighted_rmse_ci
from src.paths import RESULTS, ROBUSTNESS
from src.residual import (combine_local_and_model, make_imputer, prepare_residual_space,
                          restore)


OUT_DIR = ROBUSTNESS


PRIMARY_SEED = 0


DATASETS = ("dataset_1", "dataset_2")


SCHEMES = ("bernoulli", "gap")


BAND_LABELS = [label for _, label in GAP_BANDS]


METHOD_ORDER = ["linear_interp", "twi", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
                "residual_only", "residual_hard_cluster", "residual_soft_moe"]


FAMILIES = {"MICE step": ["pooled", "hard_cluster", "soft_moe"],
            "residual pipeline": ["residual_only", "residual_hard_cluster", "residual_soft_moe"]}


def error_sums(window: pd.DataFrame, mask: pd.DataFrame, results: dict,
               minutes_per_step: float = 5.0) -> pd.DataFrame:
    """Squared error and count per participant, method and band."""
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
    """Run the comparison per dataset, scheme and seed; finished runs are skipped."""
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
    """TWI on the seed-0 masks."""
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


def _pivot(sums: pd.DataFrame, band: str):
    sub = sums[sums["band"] == band]
    sse = sub.pivot_table(index="PtID", columns="method", values="sse", aggfunc="sum")
    n = sub.pivot_table(index="PtID", columns="method", values="n", aggfunc="sum")
    return sse.fillna(0.0), n.fillna(0.0)


def bootstrap_tables(dataset, scheme, seed=PRIMARY_SEED, B=DEFAULT_B, boot_seed=0) -> dict:
    """RMSE and paired differences with participant-bootstrap intervals."""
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


def seed_tables(dataset, scheme, seeds) -> dict:
    """Pooled RMSE per seed, method and band."""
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
    """covariate_mice out of sample: [residual | covariates], fit on train."""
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
    """Mixture routing fitted on the training rows."""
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
    """Every pooling imputer fitted on the training rows, predicting the held-out rows."""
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


def ablation_raw(datasets=DATASETS, schemes=SCHEMES) -> None:
    """The chained-equations variants on raw mg/dL: same masks, routing and participants."""
    for ds in datasets:
        df, cov, pool = _load(ds)
        for scheme in schemes:
            path = OUT_DIR / f"sums_raw_{ds}_{scheme}_seed{PRIMARY_SEED}.csv.gz"
            if path.exists():
                continue
            t0 = time.perf_counter()
            with _quiet():
                res = run_comparison(df, covariates=cov, mask_scheme=scheme, mask_frac=0.2,
                                     seed=PRIMARY_SEED, gap_length_pool=pool,
                                     residual_space=False)
            error_sums(res["window"], res["mask"], res["results"]).to_csv(path, index=False)
            print(f"  raw-scale {ds} {scheme} ({time.perf_counter() - t0:.0f}s)", flush=True)


def ablation_ungated(dataset: str, seed: int = PRIMARY_SEED) -> pd.DataFrame:
    """PR alone against chained equations run on top of it, without and with the 1-c gate."""
    df, cov, pool = _load(dataset)
    rows = []
    for scheme in SCHEMES:
        with _quiet():
            window = extract_patient_window(df, n_days=7)
            wm, mask = mask_observed_fraction(window, frac=0.2, scheme=scheme, seed=seed,
                                              gap_length_pool=pool)
            dyn = extract_routing_features(wm)
            wmr = wm.loc[dyn.index]
            ctx = prepare_residual_space(wmr, cov.reindex(wmr.index), dyn, seed=seed)
            mice = impute_pooled(ctx["residual"], seed=ctx["seed"], random_state=seed)
        cand = {"PR": restore(ctx["seed"], ctx),
                "PR+CE, ungated": restore(mice, ctx),
                "PR+CE": restore(combine_local_and_model(mice, ctx), ctx)}
        s = error_sums(window, mask, cand)
        o = s[s["band"] == "overall"].groupby("method")[["sse", "n"]].sum()
        for m, r in o.iterrows():
            rows.append({"scheme": scheme, "variant": m, "rmse": float(np.sqrt(r.sse / r.n)),
                         "cells": int(r.n)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"ablation_ungated_{dataset}.csv", index=False)
    return out


TWI_CHECK_REGS = (0.1, 1.0, 5.0)
TWI_CHECK_PARTICIPANTS = 20


def twi_standardised(dataset: str, n_jobs: int = 3, n_participants: int = TWI_CHECK_PARTICIPANTS,
                     seed: int = PRIMARY_SEED) -> pd.DataFrame:
    """TWI on raw and on standardised values, against interpolation."""
    from joblib import Parallel, delayed

    run = pd.read_pickle(OUT_DIR / f"run_{dataset}_bernoulli_seed{seed}.pkl")
    ids = sorted(run["eligible"])[:n_participants]
    Wm, truth, mask = (run[k].loc[ids] for k in ("window_masked", "window", "mask"))
    interp = Wm.apply(lambda r: pd.Series(np.interp(np.arange(len(r)), np.flatnonzero(r.notna()),
                                                    r.dropna()), index=r.index), axis=1)
    m = mask.to_numpy()

    def rmse(pred):
        return float(np.sqrt(np.mean((truth.to_numpy(float)[m] - np.asarray(pred)[m]) ** 2)))

    rows = [{"variant": "linear interpolation", "reg": np.nan, "rmse": rmse(interp),
             "seconds": 0.0, "share_with_solver_warnings": np.nan}]
    for label, standardise, reg in [("TWI, raw mg/dL", False, 0.1)] + \
            [("TWI, standardised", True, r) for r in TWI_CHECK_REGS]:
        X = Wm.to_numpy(float)
        mu, sd = np.nanmean(X, axis=1, keepdims=True), np.nanstd(X, axis=1, ddof=1, keepdims=True)
        sd = np.where((sd == 0) | ~np.isfinite(sd), 1.0, sd)
        Z = (X - mu) / sd if standardise else X
        t0 = time.perf_counter()
        out = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_twi_single_curve_quiet)(z, p=5, n1=None, reg=reg, tol=1e-4, max_iter=100)
            for z in Z)
        filled = np.array([o[0] for o in out])
        filled = filled * sd + mu if standardise else filled
        rows.append({"variant": label, "reg": reg, "rmse": rmse(filled),
                     "seconds": time.perf_counter() - t0,
                     "share_with_solver_warnings": float(np.mean([o[1] for o in out]))})
    out = pd.DataFrame(rows)
    out["rmse_ratio_to_interpolation"] = out["rmse"] / out.loc[0, "rmse"]
    base = out.loc[out["variant"] == "TWI, raw mg/dL", "seconds"].iloc[0]
    out["time_ratio_to_raw_twi"] = out["seconds"] / base
    out.to_csv(RESULTS / f"twi_standardised_{dataset}.csv", index=False)
    return out
