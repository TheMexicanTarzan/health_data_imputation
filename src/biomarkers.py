"""Preservation of the glucodensity and CGM metrics after one inserted gap in a near-complete day or week."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.data import DATASET_LOADERS, _quiet
from src.features import gap_length_distribution
from src.imputers import impute_all_methods
from src.metrics import DEFAULT_B, ENDPOINTS, cluster_weights, endpoints, w2
from src.paths import RESULTS
from src.residual import impute_residual_draws


OUT_DIR = RESULTS


N_SLOTS = 288


STEP_MIN = 5


HALF_CONTEXT = 3                     # days either side of a target day


DAY_CONDITIONS = [("1 h", 12), ("2 h", 24), ("4 h", 48), ("8 h", 96), ("16 h", 192),
                  ("empirical", None)]


WEEK_CONDITIONS = [("24 h", 288), ("48 h", 576), ("72 h", 864), ("empirical", None)]


# The eight imputers other than TWI.
PAPER_METHODS = ("linear_interp", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
                 "residual_only", "residual_hard_cluster", "residual_soft_moe")


def value_columns(df: pd.DataFrame, prefix: str = "CGM_") -> list[str]:
    return sorted((c for c in df.columns if c.startswith(prefix)),
                  key=lambda c: int(c[len(prefix):]))


def with_day_number(df: pd.DataFrame, day_col: str = "dia") -> pd.DataFrame:
    """Integer calendar day per row: dia itself, or days since 1970 for dates."""
    if pd.api.types.is_numeric_dtype(df[day_col]):
        day = df[day_col].astype(int)
    else:
        day = (pd.to_datetime(df[day_col]) - pd.Timestamp("1970-01-01")).dt.days
    return df.assign(day=day.to_numpy())


def calendar_arrays(df: pd.DataFrame) -> dict:
    """PtID -> (first day, (n_span_days, 288) array, NaN on days with no row)."""
    vals = value_columns(df)
    out = {}
    for pid, g in df.groupby("PtID", sort=True):
        d0, d1 = int(g["day"].min()), int(g["day"].max())
        arr = np.full((d1 - d0 + 1, N_SLOTS), np.nan)
        arr[g["day"].to_numpy() - d0] = g[vals].to_numpy(float)
        out[pid] = (d0, arr)
    return out


def calendar_slice(cal: dict, pid, first_day: int, n_days: int) -> np.ndarray:
    """Days first_day .. first_day + n_days - 1 of one participant, flattened."""
    d0, arr = cal[pid]
    out = np.full((n_days, N_SLOTS), np.nan)
    lo, hi = max(first_day, d0), min(first_day + n_days, d0 + len(arr))
    if hi > lo:
        out[lo - first_day:hi - first_day] = arr[lo - d0:hi - d0]
    return out.reshape(-1)


def near_complete_days(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    frac = df[value_columns(df)].notna().mean(axis=1)
    return df.loc[frac >= threshold, ["PtID", "day"]].assign(obs_frac=frac[frac >= threshold])


def near_complete_weeks(cal: dict, threshold: float = 0.95) -> pd.DataFrame:
    """Non-overlapping 7-day calendar windows with >= threshold observed, per participant."""
    rows = []
    for pid, (d0, arr) in cal.items():
        obs = np.isfinite(arr).mean(axis=1)
        k = 0
        while k + 7 <= len(arr):
            f = obs[k:k + 7].mean()
            if f >= threshold:
                rows.append({"PtID": pid, "day": d0 + k, "obs_frac": f})
                k += 7
            else:
                k += 1
    return pd.DataFrame(rows, columns=["PtID", "day", "obs_frac"])


def assign_rounds(units: pd.DataFrame, n_rounds: int, seed: int) -> list[pd.DataFrame]:
    """Round r holds each participant's r-th unit, in a per-participant random order."""
    rng = np.random.default_rng(seed)
    shuffled = (units.assign(_u=rng.random(len(units)))
                .sort_values(["PtID", "_u"])
                .assign(_rank=lambda d: d.groupby("PtID").cumcount()))
    return [shuffled[shuffled["_rank"] == r].drop(columns=["_u", "_rank"]).set_index("PtID")
            for r in range(n_rounds) if (shuffled["_rank"] == r).any()]


def empirical_episodes(df_raw: pd.DataFrame, min_len: int, max_len: int) -> np.ndarray:
    """Real dropout-episode lengths (slots), trimmed to each record's span, in [min, max]."""
    lengths = gap_length_distribution(df_raw).attrs["lengths"]
    return lengths[(lengths >= min_len) & (lengths <= max_len)]


def _gap_mask(window_true: np.ndarray, target: slice, lengths: np.ndarray,
              u: np.ndarray) -> np.ndarray:
    """One run per row inside target, start = floor(u * (span - len + 1)); observed cells only."""
    n, T = window_true.shape
    span = target.stop - target.start
    mask = np.zeros((n, T), dtype=bool)
    for i in range(n):
        L = int(min(lengths[i], span))
        s = target.start + int(np.floor(u[i] * (span - L + 1)))
        mask[i, s:s + L] = True
    return mask & np.isfinite(window_true)


def _score(ref: np.ndarray, gap: np.ndarray, pred: np.ndarray | None) -> dict:
    """Endpoints of the reconstructed target region, plus within-gap error."""
    refobs = np.isfinite(ref)
    if pred is None:
        recon = np.where(gap, np.nan, ref)
    else:
        recon = np.where(gap, pred, ref)
    recon = np.where(refobs, recon, np.nan)
    e = endpoints(recon)
    out = {k: e[k] for k in ENDPOINTS}
    out["quantiles"] = e["quantiles"]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["gap_sd_ref"] = np.nanstd(np.where(gap, ref, np.nan), axis=1)
        if pred is None:
            out["gap_rmse"] = np.full(len(ref), np.nan)
            out["gap_sd_pred"] = np.full(len(ref), np.nan)
        else:
            out["gap_rmse"] = np.sqrt(np.nanmean(np.where(gap, (pred - ref) ** 2, np.nan), axis=1))
            out["gap_sd_pred"] = np.nanstd(np.where(gap, pred, np.nan), axis=1)
    return out


def run_round(window_true: pd.DataFrame, covariates: pd.DataFrame, target: slice,
              lengths: np.ndarray, u: np.ndarray, seed: int, n_draws: int) -> dict:
    """Mask, reconstruct with every imputer and score the target region."""
    gap_all = _gap_mask(window_true.to_numpy(float), target, lengths, u)
    window_masked = window_true.mask(pd.DataFrame(gap_all, index=window_true.index,
                                                  columns=window_true.columns))
    with _quiet():
        fitted = impute_all_methods(window_masked, covariates.reindex(window_true.index),
                                    seed=seed)
    eligible = fitted["routing"]["hard_labels"].index
    pos = window_true.index.get_indexer(eligible)
    W = window_true.to_numpy(float)[pos]
    gap_full = gap_all[pos]
    preds = {m: fitted["results"][m].loc[eligible, window_true.columns].to_numpy(float)
             for m in PAPER_METHODS}
    ctx = fitted["residual_context"]
    cols = np.zeros(W.shape[1], dtype=bool)
    cols[target] = True
    draws = impute_residual_draws(ctx, n_draws=n_draws, seed=seed, columns=cols)

    ref = W[:, target]
    gap = gap_full[:, target]
    ref_e = _score(ref, np.zeros_like(gap), ref)
    scores = {"observed_only": _score(ref, gap, None)}
    for name, P in preds.items():
        scores[name] = _score(ref, gap, P[:, target])
    per_draw = [_score(ref, gap, D[:, target]) for D in draws]
    scores["_draws"] = per_draw
    return {"ref": ref_e, "scores": scores, "gap": gap, "W": W, "gap_full": gap_full,
            "preds": preds, "draw0": draws[0], "eligible": eligible, "positions": pos,
            "decay_length": ctx["seed_parts"]["decay_length"].to_numpy(float)}


def _records(res: dict, units: pd.DataFrame, cond: str, lengths: np.ndarray,
             round_id: int) -> list[dict]:
    ref, scores, gap = res["ref"], res["scores"], res["gap"]
    n_gap = gap.sum(axis=1)
    base = {"round": round_id, "condition": cond}
    recs = []

    def add(method, s, w2v, extra=None):
        for i, pid in enumerate(units.index):
            r = {**base, "PtID": pid, "day": int(units["day"].iloc[i]),
                 "gap_slots": int(lengths[i]), "gap_cells": int(n_gap[i]), "method": method,
                 "w2": float(w2v[i]), "gap_rmse": float(s["gap_rmse"][i]),
                 "gap_sd_pred": float(s["gap_sd_pred"][i]),
                 "gap_sd_ref": float(s["gap_sd_ref"][i])}
            for k in ENDPOINTS:
                r[f"ref_{k}"] = float(ref[k][i])
                r[k] = float(s[k][i])
                r[f"err_{k}"] = float(s[k][i] - ref[k][i])
                r[f"abs_{k}"] = abs(r[f"err_{k}"])
            if extra:
                r.update({k: float(v[i]) for k, v in extra.items()})
            recs.append(r)

    for m in ("observed_only",) + PAPER_METHODS:
        add(m, scores[m], w2(scores[m]["quantiles"], ref["quantiles"]))

    draws = scores["_draws"]
    # ou_bridge: expected error of a single draw (errors averaged over draws).
    stack = {k: np.stack([d[k] for d in draws]) for k in ENDPOINTS}
    w2s = np.stack([w2(d["quantiles"], ref["quantiles"]) for d in draws])
    mse = np.stack([d["gap_rmse"] ** 2 for d in draws])
    sdp = np.stack([d["gap_sd_pred"] for d in draws])
    s_draw = {k: stack[k].mean(0) for k in ENDPOINTS}
    s_draw.update(gap_rmse=np.sqrt(mse.mean(0)), gap_sd_pred=sdp.mean(0),
                  gap_sd_ref=draws[0]["gap_sd_ref"])
    rows_before = len(recs)
    add("ou_bridge", s_draw, w2s.mean(0))
    # abs errors for ou_bridge must be E|err_d|, not |E err_d|: patch them in.
    for j, r in enumerate(recs[rows_before:]):
        for k in ENDPOINTS:
            r[f"abs_{k}"] = float(np.mean(np.abs(stack[k][:, j] - ref[k][j])))
    # ou_bridge_mi: the endpoint averaged over draws, scored once.
    qbar = np.stack([d["quantiles"] for d in draws]).mean(0)
    s_mi = {k: stack[k].mean(0) for k in ENDPOINTS}
    s_mi.update(gap_rmse=np.full(len(qbar), np.nan), gap_sd_pred=np.full(len(qbar), np.nan),
                gap_sd_ref=draws[0]["gap_sd_ref"])
    add("ou_bridge_mi", s_mi, w2(qbar, ref["quantiles"]))
    return recs


def run_cohort(dataset: str, unit: str = "day", n_rounds: int = 7, n_draws: int = 20,
               seed: int = 0, threshold: float = 0.95) -> dict:
    t0 = time.perf_counter()
    df_raw, covariates = DATASET_LOADERS[dataset]()
    df = with_day_number(df_raw)
    cal = calendar_arrays(df)

    if unit == "day":
        units = near_complete_days(df, threshold)
        conditions = DAY_CONDITIONS
        episodes = empirical_episodes(df_raw, 12, N_SLOTS - 1)
        n_days_window, target = 2 * HALF_CONTEXT + 1, slice(HALF_CONTEXT * N_SLOTS,
                                                            (HALF_CONTEXT + 1) * N_SLOTS)
        offset = -HALF_CONTEXT
    else:
        units = near_complete_weeks(cal, threshold)
        conditions = WEEK_CONDITIONS
        episodes = empirical_episodes(df_raw, 12, 6 * N_SLOTS)
        n_days_window, target, offset = 7, slice(0, 7 * N_SLOTS), 0

    all_lengths = gap_length_distribution(df_raw).attrs["lengths"]
    eligibility = {
        "dataset": dataset, "unit": unit, "threshold": threshold,
        "n_units": int(len(units)), "n_participants": int(units["PtID"].nunique()),
        "units_per_participant_median": float(units.groupby("PtID").size().median()),
        "n_participants_in_cohort": int(df["PtID"].nunique()),
        "n_days_in_cohort": int(len(df)),
        "empirical_pool_size": int(len(episodes)),
        "empirical_pool_median_h": float(np.median(episodes) * STEP_MIN / 60),
        "episodes_ge_1h_total": int((all_lengths >= 12).sum()),
        "episodes_ge_1h_excluded_too_long": int((all_lengths > episodes.max()).sum()),
        "n_rounds": n_rounds, "n_draws": n_draws, "seed": seed,
    }

    rounds = assign_rounds(units, n_rounds, seed)
    eligibility["units_used"] = int(sum(len(r) for r in rounds))
    eligibility["participants_used"] = int(len(set().union(*[set(r.index) for r in rounds])))
    rng = np.random.default_rng(seed + 1)
    columns = [f"t{i:04d}" for i in range(n_days_window * N_SLOTS)]
    records, examples, dropped = [], {}, 0
    for r_id, ru in enumerate(rounds):
        W = np.vstack([calendar_slice(cal, pid, int(d) + offset, n_days_window)
                       for pid, d in zip(ru.index, ru["day"])])
        window_true = pd.DataFrame(W, index=ru.index.rename("PtID"), columns=columns)
        u = rng.random(len(ru))
        emp = rng.choice(episodes, size=len(ru))
        for cond, fixed in conditions:
            lengths = np.full(len(ru), fixed) if fixed is not None else emp
            res = run_round(window_true, covariates, target, lengths, u,
                            seed=seed + 1000 * r_id, n_draws=n_draws)
            pos = res["positions"]
            records += _records(res, ru.iloc[pos], cond, lengths[pos], r_id)
            dropped += len(ru) - len(pos)
            if r_id == 0:
                examples[cond] = res
            print(f"  {dataset} {unit} round {r_id + 1}/{len(rounds)} [{cond}] "
                  f"n={len(pos)}/{len(ru)}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    stem = f"biomarkers_{dataset}_{unit}"
    pd.DataFrame.from_records(records).to_csv(OUT_DIR / f"{stem}.csv", index=False)
    eligibility["unit_conditions_not_routing_eligible"] = int(dropped)
    eligibility["unit_conditions_total"] = int(eligibility["units_used"] * len(conditions))
    (OUT_DIR / f"{stem}_eligibility.json").write_text(json.dumps(eligibility, indent=1))
    ex = {}
    for cond, res in examples.items():
        key = cond.replace(" ", "")
        ex[f"{key}__W"] = res["W"][:, target]
        ex[f"{key}__gap"] = res["gap"]
        for m, P in res["preds"].items():
            ex[f"{key}__{m}"] = P[:, target]
        ex[f"{key}__ou_draw0"] = res["draw0"][:, target]
        ex[f"{key}__PtID"] = np.asarray(res["eligible"])
        ex[f"{key}__day"] = rounds[0]["day"].to_numpy()[res["positions"]]
    np.savez_compressed(OUT_DIR / f"{stem}_examples.npz", **ex)
    eligibility["runtime_s"] = round(time.perf_counter() - t0, 1)
    (OUT_DIR / f"{stem}_eligibility.json").write_text(json.dumps(eligibility, indent=1))
    return eligibility


ERROR_METRICS = ["w2", "abs_mean", "abs_cv", "abs_tir", "abs_tbr70", "abs_tbr54",
                 "abs_tar180", "abs_tar250"]


BIAS_METRICS = ["err_mean", "err_cv", "err_tir", "err_tbr70", "err_tbr54", "err_tar180",
                "err_tar250"]


def summarize(df: pd.DataFrame, B: int = DEFAULT_B, seed: int = 0, conditions=None) -> pd.DataFrame:
    """Mean errors per condition and method with 95% participant-bootstrap intervals."""
    pts = np.sort(df["PtID"].unique())
    W = cluster_weights(len(pts), B=B, seed=seed)
    conds = list(conditions or df["condition"].unique()) + ["overall"]
    rows = []
    for cond in conds:
        sub = df if cond == "overall" else df[df["condition"] == cond]
        for method, g in sub.groupby("method"):
            g = g.assign(sse=g["gap_rmse"] ** 2 * g["gap_cells"])
            per = g.groupby("PtID").agg(
                days=("w2", "size"), cells=("gap_cells", "sum"), sse=("sse", "sum"),
                sdp=("gap_sd_pred", "sum"), sdr=("gap_sd_ref", "sum"),
                **{m: (m, "sum") for m in ERROR_METRICS + BIAS_METRICS}).reindex(pts).fillna(0.0)
            row = {"condition": cond, "method": method, "days": int(per["days"].sum()),
                   "participants": int((per["days"] > 0).sum())}
            n = per["days"].to_numpy(float)
            for m in ERROR_METRICS + BIAS_METRICS:
                v = per[m].to_numpy(float)
                b = (W @ v) / (W @ n)
                row[m] = v.sum() / n.sum()
                row[f"{m}_lo"], row[f"{m}_hi"] = np.quantile(b, [0.025, 0.975])
            if g["gap_rmse"].notna().any():
                sse, cells = per["sse"].to_numpy(float), per["cells"].to_numpy(float)
                b = np.sqrt((W @ sse) / (W @ cells))
                row["gap_rmse"] = np.sqrt(sse.sum() / cells.sum())
                row["gap_rmse_lo"], row["gap_rmse_hi"] = np.quantile(b, [0.025, 0.975])
                sdp, sdr = per["sdp"].to_numpy(float), per["sdr"].to_numpy(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    b = (W @ sdp) / (W @ sdr)
                row["sd_ratio"] = sdp.sum() / sdr.sum()
                row["sd_ratio_lo"], row["sd_ratio_hi"] = np.nanquantile(b, [0.025, 0.975])
            rows.append(row)
    return pd.DataFrame(rows)
