"""Between-arm contrasts in Dataset 2, weeks 26-52."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.data import DATA_PATHS, DATASET_LOADERS, _quiet
from src.imputers import extract_routing_features, impute_all_methods, impute_linear_interp
from src.metrics import DEFAULT_B, ENDPOINTS, endpoints, stratified_cluster_weights
from src.paths import RESULTS
from src.residual import prepare_residual_space, restore


OUT_DIR = RESULTS


N_SLOTS = 288


WINDOW = (182, 364)          # days after randomization: weeks 26-52


BLOCK_DAYS = 7


MIN_OBS = N_SLOTS            # at least one day-equivalent of readings in the window


ARMS = ("RT-CGM", "Control")


BLOCK_METHODS = ("linear_interp", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
                 "residual_only", "residual_hard_cluster", "residual_soft_moe")


PHASES = [(-np.inf, 0, "before randomization"),
          (0, 182, "weeks 0-26 (randomized phase)"),
          (182, 364, "weeks 26-52 (both arms on RT-CGM)"),
          (364, np.inf, "after week 52")]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(daily CGM rows with rel_day and arm, per-participant arm table, covariates)."""
    df, covariates = DATASET_LOADERS["dataset_2"]()
    pt = pd.read_csv(DATA_PATHS["dataset_2"]["demo"])
    pt = pt.assign(RandDate=pd.to_datetime(pt["RandDt"]).dt.normalize())[
        ["PtID", "TxGroup", "RandDate"]]
    df = df.merge(pt, on="PtID", how="inner")
    df = df.assign(rel_day=(pd.to_datetime(df["dia"]) - df["RandDate"]).dt.days)
    return df, pt.set_index("PtID"), covariates


def _value_cols(df):
    return sorted((c for c in df.columns if c.startswith("CGM_")), key=lambda c: int(c[4:]))


def phase_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Days and participants per arm and trial phase, and participants per week."""
    obs = df[_value_cols(df)].notna().mean(axis=1)
    d = df.assign(obs=obs.to_numpy())
    rows = []
    for lo, hi, name in PHASES:
        for arm in ARMS:
            s = d[(d["TxGroup"] == arm) & (d["rel_day"] >= lo) & (d["rel_day"] < hi)]
            rows.append({"phase": name, "arm": arm, "participants": s["PtID"].nunique(),
                         "days": len(s), "observed_share": s["obs"].mean() if len(s) else np.nan})
    phases = pd.DataFrame(rows)
    weekly = (d.assign(week=np.floor(d["rel_day"] / 7).astype(int))
              .groupby(["week", "TxGroup"])["PtID"].nunique().unstack("TxGroup").fillna(0)
              .astype(int))
    return phases, weekly


def window_matrix(df: pd.DataFrame, window=WINDOW) -> pd.DataFrame:
    """Participants x (n_days * 288) on the rel-day grid, NaN where nothing was recorded."""
    lo, hi = window
    vals = _value_cols(df)
    sub = df[(df["rel_day"] >= lo) & (df["rel_day"] < hi)]
    n_days = hi - lo
    ids = sorted(sub["PtID"].unique())
    pos = {p: i for i, p in enumerate(ids)}
    M = np.full((len(ids), n_days, N_SLOTS), np.nan)
    M[sub["PtID"].map(pos).to_numpy(), sub["rel_day"].to_numpy() - lo] = sub[vals].to_numpy(float)
    cols = [f"t{i:05d}" for i in range(n_days * N_SLOTS)]
    return pd.DataFrame(M.reshape(len(ids), -1), index=pd.Index(ids, name="PtID"), columns=cols)


def _runs(isnan_row: np.ndarray):
    """(starts, lengths) of NaN runs."""
    if not isnan_row.any():
        return np.empty(0, int), np.empty(0, int)
    change = np.flatnonzero(np.diff(isnan_row.astype(np.int8))) + 1
    st = np.concatenate(([0], change))
    en = np.concatenate((change, [isnan_row.size]))
    keep = isnan_row[st]
    return st[keep], (en - st)[keep]


def arm_missingness(W: pd.DataFrame, arm: pd.Series) -> dict:
    """Per arm: pool of real episode lengths and of per-participant missing shares."""
    X = W.to_numpy(float)
    out = {}
    for a in ARMS:
        lengths, shares = [], []
        for i in np.flatnonzero((arm.reindex(W.index) == a).to_numpy()):
            ok = np.flatnonzero(np.isfinite(X[i]))
            if ok.size == 0:
                continue
            span = ~np.isfinite(X[i, ok[0]:ok[-1] + 1])
            _, ln = _runs(span)
            lengths.extend(ln.tolist())
            shares.append(span.mean())
        out[a] = {"lengths": np.asarray(lengths, int), "shares": np.asarray(shares, float)}
    return out


def mask_by_arm(W: pd.DataFrame, arm: pd.Series, pools: dict, seed: int,
                max_rounds: int = 60) -> np.ndarray:
    """Arm-specific gap-realistic mask."""
    rng = np.random.default_rng(seed)
    X = W.to_numpy(float)
    observed = np.isfinite(X)
    mask = np.zeros_like(observed)
    arms = arm.reindex(W.index).to_numpy()
    for i in range(len(X)):
        ok = np.flatnonzero(observed[i])
        if ok.size == 0 or arms[i] not in pools:
            continue
        lo, hi = ok[0], ok[-1] + 1
        pool = pools[arms[i]]
        target = int(round(rng.choice(pool["shares"]) * ok.size))
        for _ in range(max_rounds):
            remaining = target - int(mask[i].sum())
            if remaining <= 0:
                break
            ln = rng.choice(pool["lengths"], size=max(1, remaining))
            ln = np.minimum(ln, remaining)
            keep = np.cumsum(ln) <= remaining
            keep[0] = True
            ln = ln[keep]
            starts = rng.integers(lo, np.maximum(lo + 1, hi - ln + 1))
            for s, L in zip(starts, ln):
                mask[i, s:s + L] = True
            mask[i] &= observed[i]
    return mask


def reconstruct(W: pd.DataFrame, mask: np.ndarray, covariates: pd.DataFrame,
                seed: int, verbose: bool = True) -> dict:
    """Every method's values over the window, as float32."""
    t0 = time.perf_counter()
    Wm = W.mask(pd.DataFrame(mask, index=W.index, columns=W.columns))
    cov = covariates.reindex(W.index)
    out = {}
    with _quiet():
        out["linear_interp_26w"] = impute_linear_interp(Wm).to_numpy(np.float32)
        dyn = extract_routing_features(Wm)
        ctx = prepare_residual_space(Wm, cov, dyn, seed=seed)
        out["residual_only_26w"] = restore(ctx["seed"], ctx).to_numpy(np.float32)
    del ctx
    if verbose:
        print(f"    26-week methods done ({time.perf_counter() - t0:.0f}s)", flush=True)

    n_blocks = W.shape[1] // (BLOCK_DAYS * N_SLOTS)
    for m in BLOCK_METHODS:
        out[m] = np.full(W.shape, np.nan, dtype=np.float32)
    Xm = Wm.to_numpy(float)
    for b in range(n_blocks):
        sl = slice(b * BLOCK_DAYS * N_SLOTS, (b + 1) * BLOCK_DAYS * N_SLOTS)
        rows = np.flatnonzero(np.isfinite(W.iloc[:, sl].to_numpy()).any(axis=1))
        if rows.size < 20:
            continue
        cols = [f"t{i:04d}" for i in range(sl.stop - sl.start)]
        blk = pd.DataFrame(Xm[rows, sl], index=W.index[rows], columns=cols)
        with _quiet():
            fitted = impute_all_methods(blk, cov.loc[blk.index], seed=seed + b)
        eligible = fitted["routing"]["hard_labels"].index
        pos = W.index.get_indexer(eligible)
        for m in BLOCK_METHODS:
            out[m][pos, sl] = fitted["results"][m].loc[eligible, cols].to_numpy(np.float32)
        if verbose and (b + 1) % 5 == 0:
            print(f"    block {b + 1}/{n_blocks} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return out


def participant_endpoints(W: pd.DataFrame, mask: np.ndarray, recon: dict) -> tuple[dict, dict, dict]:
    """Endpoints per participant, on own coverage and on common support."""
    X = W.to_numpy(float)
    ref_obs = np.isfinite(X)
    filled = {m: mask & np.isfinite(P) for m, P in recon.items()}
    common = np.logical_and.reduce(list(filled.values())) if filled else mask
    own = {"reference": endpoints(X), "observed_only": endpoints(np.where(mask, np.nan, X))}
    com = dict(own)
    unfilled = {}
    for m, P in recon.items():
        R = np.where(ref_obs, np.where(mask, P, X), np.nan)
        unfilled[m] = int((mask & ~np.isfinite(R)).sum())
        own[m] = endpoints(R)
        com[m] = endpoints(np.where(mask & ~common, np.nan, R))
    meta = {"unfilled_masked_cells": unfilled, "masked_cells": int(mask.sum()),
            "common_support_masked_cells": int(common.sum())}
    return own, com, meta


def contrasts(ep: dict, arm: np.ndarray, W_boot: np.ndarray | None = None) -> pd.DataFrame:
    """Between-arm contrast per endpoint and method, with errors and intervals."""
    is_rt = (arm == "RT-CGM").astype(float)
    is_c = (arm == "Control").astype(float)
    methods = [m for m in ep if not m.startswith("_")]

    def delta(vals, w):            # vals (n,) or (n, 100); w (B, n) or (n,)
        v = np.nan_to_num(vals)
        ok = np.isfinite(vals) if vals.ndim == 1 else np.isfinite(vals).all(axis=1)
        wr, wc = w * is_rt * ok, w * is_c * ok
        if vals.ndim == 1:
            return (wr @ v) / wr.sum(-1) - (wc @ v) / wc.sum(-1)
        return (wr @ v) / wr.sum(-1)[..., None] - (wc @ v) / wc.sum(-1)[..., None]

    ones = np.ones(len(arm))
    rows = []
    for m in methods:
        for k in list(ENDPOINTS) + ["glucodensity"]:
            if k == "glucodensity":
                dq_ref, dq = delta(ep["reference"]["quantiles"], ones), delta(ep[m]["quantiles"], ones)
                est, err = np.nan, float(np.sqrt(np.mean((dq - dq_ref) ** 2)))
                ref_val = float(np.sqrt(np.mean(dq_ref ** 2)))
            else:
                ref_val = float(delta(ep["reference"][k], ones))
                est = float(delta(ep[m][k], ones))
                err = abs(est - ref_val)
            row = {"method": m, "endpoint": k, "delta_reference": ref_val,
                   "delta_hat": est, "abs_error": err}
            if W_boot is not None:
                if k == "glucodensity":
                    bq_ref = delta(ep["reference"]["quantiles"], W_boot)
                    bq = delta(ep[m]["quantiles"], W_boot)
                    be = np.sqrt(np.mean((bq - bq_ref) ** 2, axis=1))
                    bd = np.full(len(be), np.nan)
                    bref = np.sqrt(np.mean(bq_ref ** 2, axis=1))
                else:
                    bref = delta(ep["reference"][k], W_boot)
                    bd = delta(ep[m][k], W_boot)
                    be = np.abs(bd - bref)
                row.update(abs_error_ci_low=float(np.nanquantile(be, 0.025)),
                           abs_error_ci_high=float(np.nanquantile(be, 0.975)),
                           delta_reference_ci_low=float(np.nanquantile(bref, 0.025)),
                           delta_reference_ci_high=float(np.nanquantile(bref, 0.975)))
                if k != "glucodensity":
                    row.update(delta_hat_ci_low=float(np.nanquantile(bd, 0.025)),
                               delta_hat_ci_high=float(np.nanquantile(bd, 0.975)),
                               signed_error=est - ref_val,
                               signed_error_ci_low=float(np.nanquantile(bd - bref, 0.025)),
                               signed_error_ci_high=float(np.nanquantile(bd - bref, 0.975)))
            rows.append(row)
    return pd.DataFrame(rows)


def rmse_sums(W: pd.DataFrame, mask: np.ndarray, arm: pd.Series, recon: dict, seed: int) -> None:
    """Per participant and method: squared error and count at the masked cells."""
    X = W.to_numpy(float)
    filled = {m: mask & np.isfinite(P) for m, P in recon.items()}
    both = filled["linear_interp"] & filled["residual_only"]
    common = np.logical_and.reduce(list(filled.values()))
    rows = []
    for m, P in recon.items():
        for name, sel in (("own coverage", filled[m]), ("both PR and Interpolation", both),
                          ("common support", common)):
            d2 = np.where(sel, (P.astype(float) - X) ** 2, 0.0)
            rows.append(pd.DataFrame({"PtID": W.index, "arm": arm.to_numpy(), "seed": seed,
                                      "method": m, "support": name,
                                      "sse": d2.sum(1), "n": sel.sum(1)}))
    pd.concat(rows, ignore_index=True).to_csv(OUT_DIR / f"trial_rmse_sums_seed{seed}.csv.gz",
                                              index=False)


def run(seeds=(0,), B: int = DEFAULT_B, window=WINDOW) -> dict:
    t0 = time.perf_counter()
    df, arms, covariates = load()
    phases, weekly = phase_table(df)
    W = window_matrix(df, window)
    n_obs = np.isfinite(W.to_numpy()).sum(axis=1)
    W = W[n_obs >= MIN_OBS]
    arm = arms["TxGroup"].reindex(W.index)
    pools = arm_missingness(W, arm)
    del df
    print(f"window {window}: {len(W)} participants "
          f"({(arm == 'RT-CGM').sum()} RT-CGM / {(arm == 'Control').sum()} control); "
          f"loaded in {time.perf_counter() - t0:.0f}s", flush=True)

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    phases.to_csv(OUT_DIR / "trial_phase_table.csv", index=False)
    weekly.to_csv(OUT_DIR / "trial_weekly_participants.csv")
    summary = {
        "window_days": list(window),
        "n_participants": {a: int((arm == a).sum()) for a in ARMS},
        "observed_share_in_span": {a: float(1 - pools[a]["shares"].mean()) for a in ARMS},
        "missing_share_median": {a: float(np.median(pools[a]["shares"])) for a in ARMS},
        "episodes": {a: int(len(pools[a]["lengths"])) for a in ARMS},
        "episodes_single_reading_pct": {a: float(100 * (pools[a]["lengths"] == 1).mean()) for a in ARMS},
        "missing_time_in_episodes_ge_1h_pct": {
            a: float(100 * pools[a]["lengths"][pools[a]["lengths"] >= 12].sum()
                     / pools[a]["lengths"].sum()) for a in ARMS},
        "B": B, "seeds": list(seeds),
    }
    # Run-length pools for the figure.
    np.savez_compressed(OUT_DIR / "trial_arm_pools.npz",
                        **{f"{a}__{k}": v for a in ARMS for k, v in pools[a].items()})

    Wb = stratified_cluster_weights(arm.to_numpy(), B=B, seed=2024)
    all_tables, per_participant = [], []
    for s in seeds:
        mask = mask_by_arm(W, arm, pools, seed=s)
        X = W.to_numpy(float)
        obs = np.isfinite(X)
        achieved = {a: float(mask[(arm == a).to_numpy()].sum()
                             / obs[(arm == a).to_numpy()].sum()) for a in ARMS}
        print(f"  seed {s}: masked share of observed cells {achieved}", flush=True)
        recon = reconstruct(W, mask, covariates, seed=s)
        ep, ep_common, meta = participant_endpoints(W, mask, recon)
        rmse_sums(W, mask, arm, recon, s)
        all_tables.append(contrasts(ep, arm.to_numpy(), Wb).assign(seed=s, support="own coverage"))
        all_tables.append(contrasts(ep_common, arm.to_numpy(), Wb)
                          .assign(seed=s, support="common support"))
        summary.setdefault("masked_share_of_observed", {})[str(s)] = achieved
        summary.setdefault("coverage", {})[str(s)] = meta
        for support, e in (("own coverage", ep), ("common support", ep_common)):
            pp = pd.DataFrame({"PtID": W.index, "arm": arm.to_numpy(), "seed": s,
                               "support": support})
            for m in e:
                for k in ENDPOINTS:
                    pp[f"{m}__{k}"] = e[m][k]
            per_participant.append(pp)
        if s == seeds[0]:
            np.savez_compressed(
                OUT_DIR / f"trial_quantiles_seed{s}.npz", arm=arm.to_numpy(),
                **{m: ep[m]["quantiles"] for m in ep},
                **{f"{m}__common": ep_common[m]["quantiles"] for m in ep_common})
        del recon
        pd.concat(all_tables).to_csv(OUT_DIR / "trial_contrasts.csv", index=False)
        pd.concat(per_participant).to_csv(OUT_DIR / "trial_participant_endpoints.csv", index=False)
        summary["runtime_s"] = round(time.perf_counter() - t0, 1)
        (OUT_DIR / "trial_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
