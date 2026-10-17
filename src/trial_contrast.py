"""
R7 -- is the between-arm contrast of Dataset 2 (JDRF RT-CGM trial) preserved
when each arm's own missingness is imposed and then reconstructed?

What the extract contains, and the window that follows from it
---------------------------------------------------------------
:func:`phase_table` places every recorded day relative to the participant's
randomization date (``RandDt`` in ``tblAPtSummary``). In this extract the
RT-CGM arm has CGM from randomization onward, while the **control arm has no
CGM before about day 174** -- none of the blinded wear at baseline, week 13 or
week 26 that the protocol describes is present. The randomized-phase contrast
(RT-CGM against blinded control, weeks 0-26) therefore cannot be computed from
these files. The only weeks in which both arms were monitored are those after
week 26, when controls started RT-CGM and the RT-CGM arm continued; the
analysis is restricted to that window, days [182, 364) after randomization
(weeks 26-52). The contrast there is between randomized groups, but it is
"RT-CGM months 7-12" against "RT-CGM months 1-6", not RT-CGM against control
care, and is reported as such.

Endpoints and contrast
----------------------
Per participant, over every observed reading in the window: mean, CV, TIR,
TBR (<70, <54), TAR (>180, >250) and the quantile function on 100 levels
(:mod:`src.glucometrics`). Delta = mean over RT-CGM participants minus mean over
control participants. For the glucodensity, Delta_Q(p) is the difference of
the arms' mean quantile functions, and the error of an estimate is the L2 norm
||Delta_Q_hat - Delta_Q|| = sqrt(mean_p (Delta_Q_hat(p) - Delta_Q(p))^2).

Arm-specific gap-realistic masking
----------------------------------
For each arm separately, the real dropout episodes inside participants'
observed spans in the window form a pool of run lengths, and each
participant's missing share (missing cells / span) forms a pool of shares.
Each participant then draws a target share from their *own arm's* pool and has
that fraction of their observed cells removed as contiguous runs whose
lengths are drawn from their arm's run pool (each run capped at the remaining
budget, as in :func:`~src.cgm_imputation_comparison.mask_observed_fraction`).

Methods
-------
``observed_only``          endpoints from the readings left after masking.
the paper's eight          ``linear_interp``, ``pooled``, ``hard_cluster``,
imputers (TWI aside)       ``soft_moe``, ``covariate_mice``, ``residual_only``,
                           ``residual_hard_cluster``, ``residual_soft_moe``, run
                           on consecutive 7-day blocks -- the validation
                           protocol's window -- by ``impute_all_methods``, i.e.
                           with routing fitted per block on the masked block and
                           every method restricted to its routing-eligible rows.
                           (A 52,416-column chained-equations fit over the whole
                           window is not tractable.)
``linear_interp_26w``      interpolation over the whole 26-week record.
``residual_only_26w``      the personalised reconstruction fitted once on the
                           whole 26-week window (per-participant level, profile
                           and L from 26 weeks; cohort quantities across all
                           participants) -- to separate the effect of the
                           window from that of the method.

Reconstructed endpoints are computed over the reference's observed cells:
kept readings plus the method's values at the masked ones. Each method is
scored on its own coverage and on the common support of all methods (see
:func:`participant_endpoints`). Intervals resample participants within arm
(B = 200, ``glucometrics.DEFAULT_B``).

    python -m src.trial_contrast --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.cgm_imputation_comparison import (
    extract_routing_features,
    impute_all_methods,
    impute_linear_interp,
)
from src.experiment_2_pipeline import DATA_PATHS, DATASET_LOADERS, _quiet
from src.glucometrics import DEFAULT_B, ENDPOINTS, endpoints, stratified_cluster_weights
from src.residual_imputation import prepare_residual_space, restore

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "output_revisions"
N_SLOTS = 288
WINDOW = (182, 364)          # days after randomization: weeks 26-52
BLOCK_DAYS = 7
MIN_OBS = N_SLOTS            # at least one day-equivalent of readings in the window
ARMS = ("RT-CGM", "Control")
# The paper's eight imputers (TWI aside), run on 7-day blocks exactly as in the
# validation protocol, plus the two MICE-free ones over the whole 26-week window.
BLOCK_METHODS = ("linear_interp", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
                 "residual_only", "residual_hard_cluster", "residual_soft_moe")
WINDOW_METHODS = ("linear_interp_26w", "residual_only_26w")
METHODS = ("observed_only",) + BLOCK_METHODS + WINDOW_METHODS

PHASES = [(-np.inf, 0, "before randomization"),
          (0, 182, "weeks 0-26 (randomized phase)"),
          (182, 364, "weeks 26-52 (both arms on RT-CGM)"),
          (364, np.inf, "after week 52")]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Arm-specific masking
# ---------------------------------------------------------------------------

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
    """
    Boolean mask of artificially removed cells. Each participant draws a target
    share from their arm's pool and loses that fraction of their observed cells
    to runs drawn from their arm's run pool, placed within their observed span.

    Runs are placed in batches whose lengths sum to at most the remaining
    budget, so a batch can never overshoot the target; a run landing on cells
    that are already missing or already masked removes fewer cells than its
    length, and the next batch tops that up.
    """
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


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def reconstruct(W: pd.DataFrame, mask: np.ndarray, covariates: pd.DataFrame,
                seed: int, verbose: bool = True) -> dict:
    """
    Every method's values over the whole window (observed cells untouched),
    stored as float32 -- eleven 434 x 52,416 arrays would not fit in float64.
    """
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
        # Everyone with a reference reading in the block is offered to the
        # imputers, including participants whose block was masked completely;
        # those cannot be routed, so the routing-eligibility rule leaves them out.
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
    """
    Endpoints per participant: reference, observed-only, and each method --
    scored twice.

    *Own coverage*: every masked cell a method fills counts, and a masked cell
    it leaves empty (a participant-week with no reading left, which a 7-day
    window cannot reconstruct) is simply absent, as in observed-only.
    *Common support*: only the masked cells that **every** method fills count,
    for every method. Own coverage is how each method would be used; common
    support compares them on identical readings.
    """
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


# ---------------------------------------------------------------------------
# Contrast and its errors
# ---------------------------------------------------------------------------

def contrasts(ep: dict, arm: np.ndarray, W_boot: np.ndarray | None = None) -> pd.DataFrame:
    """
    Delta (RT-CGM minus control) per endpoint and method, its absolute error
    against the reference Delta, and -- with bootstrap weights -- intervals.
    The glucodensity row is the L2 norm of the quantile-function contrast.
    """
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
                # The interval of |Delta_hat - Delta| (and of an L2 norm) is pushed
                # away from 0 by the absolute value itself; the signed error's
                # interval is the one that says whether 0 -- a preserved contrast --
                # is plausible.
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

    OUT_DIR.mkdir(exist_ok=True)
    phases.to_csv(OUT_DIR / "r7_phase_table.csv", index=False)
    weekly.to_csv(OUT_DIR / "r7_weekly_participants.csv")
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
    np.savez_compressed(OUT_DIR / "r7_arm_pools.npz",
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
                OUT_DIR / f"r7_quantiles_seed{s}.npz", arm=arm.to_numpy(),
                **{m: ep[m]["quantiles"] for m in ep},
                **{f"{m}__common": ep_common[m]["quantiles"] for m in ep_common})
        del recon
        pd.concat(all_tables).to_csv(OUT_DIR / "r7_contrasts.csv", index=False)
        pd.concat(per_participant).to_csv(OUT_DIR / "r7_participant_endpoints.csv", index=False)
        summary["runtime_s"] = round(time.perf_counter() - t0, 1)
        (OUT_DIR / "r7_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="R7 trial-contrast preservation (Dataset 2)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--B", type=int, default=DEFAULT_B)
    p.add_argument("--window", type=int, nargs=2, default=list(WINDOW))
    a = p.parse_args(argv)
    print(run(tuple(a.seeds), a.B, tuple(a.window)))


if __name__ == "__main__":
    main()
