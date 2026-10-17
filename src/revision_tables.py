"""
Formatted tables for ``revisions.ipynb``, built from what the revision
scripts wrote to ``output_revisions/``. Nothing here fits a model; every
function reads saved outputs and reshapes them, so the notebook re-runs in
seconds. Each table is also written to ``output_revisions/tables/`` as CSV.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.glucometrics import ENDPOINT_LABELS

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "output_revisions"
TAB = OUT / "tables"
ROB = OUT / "robustness"

COHORTS = {"dataset_1": "Dataset 1", "dataset_2": "Dataset 2"}
# The paper's eight imputers (TWI aside), in the order of its tables.
PAPER_METHODS = ["linear_interp", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
                 "residual_only", "residual_hard_cluster", "residual_soft_moe"]
R6_METHODS = ["observed_only"] + PAPER_METHODS + ["ou_bridge", "ou_bridge_mi"]
R7_METHODS = ["observed_only"] + PAPER_METHODS + ["linear_interp_26w", "residual_only_26w"]
METHOD_NAMES = {
    "observed_only": "observed only", "linear_interp": "linear interpolation",
    "pooled": "pooled MICE", "hard_cluster": "MICE, hard routing",
    "soft_moe": "MICE, soft routing", "covariate_mice": "MICE + covariate columns",
    "residual_only": "personalized reconstruction",
    "residual_hard_cluster": "personalized, hard routing",
    "residual_soft_moe": "personalized, soft routing",
    "ou_bridge": "personalized, OU-bridge (one draw)",
    "ou_bridge_mi": "personalized, OU-bridge (mean of draws)",
    "linear_interp_26w": "linear interpolation (26-week window)",
    "residual_only_26w": "personalized (26-week window)",
    "twi": "twi",
}


def _ci(est, lo, hi, d=2):
    if not np.isfinite(est):
        return ""
    return f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv")
    return df


# ---------------------------------------------------------------------------
# R6
# ---------------------------------------------------------------------------

def r6_eligibility() -> pd.DataFrame:
    rows = []
    for ds, name in COHORTS.items():
        for unit in ("day", "week"):
            p = OUT / f"r6_{ds}_{unit}_eligibility.json"
            if not p.exists():
                continue
            e = json.loads(p.read_text())
            rows.append({"cohort": name, "unit": unit,
                         "eligible units (>= 95% observed)": e["n_units"],
                         "participants with >= 1": e["n_participants"],
                         "units per participant (median)": e["units_per_participant_median"],
                         "units analysed": e["units_used"],
                         "participants analysed": e["participants_used"],
                         "empirical episode pool": e["empirical_pool_size"],
                         "empirical pool median (h)": round(e["empirical_pool_median_h"], 2),
                         "episodes >= 1 h too long for the unit": e["episodes_ge_1h_excluded_too_long"],
                         "OU-bridge draws": e["n_draws"],
                         "unit x gap conditions scored": (e.get("unit_conditions_total", np.nan)
                                                          - e.get("unit_conditions_not_routing_eligible", 0)),
                         "dropped as not routing-eligible": e.get("unit_conditions_not_routing_eligible", np.nan)})
    return _save(pd.DataFrame(rows).set_index(["cohort", "unit"]), "r6_eligibility")


def r6_table(dataset: str, unit: str = "day",
             metrics=("w2", "abs_mean", "abs_cv", "abs_tir", "abs_tbr70", "abs_tbr54",
                      "abs_tar180", "abs_tar250"),
             methods=tuple(R6_METHODS)) -> pd.DataFrame:
    """Mean error per day [95% participant-bootstrap CI], by condition and method."""
    s = pd.read_csv(OUT / f"r6_{dataset}_{unit}_summary.csv")
    labels = {"w2": "W2 (mg/dL)", "abs_mean": "|d mean| (mg/dL)", "abs_cv": "|d CV| (pp)",
              "abs_tir": "|d TIR| (pp)", "abs_tbr70": "|d TBR<70| (pp)",
              "abs_tbr54": "|d TBR<54| (pp)", "abs_tar180": "|d TAR>180| (pp)",
              "abs_tar250": "|d TAR>250| (pp)"}
    out = []
    for _, r in s.iterrows():
        if r["method"] not in methods:
            continue
        row = {"gap": r["condition"], "method": METHOD_NAMES[r["method"]]}
        for m in metrics:
            row[labels[m]] = _ci(r[m], r[f"{m}_lo"], r[f"{m}_hi"])
        out.append(row)
    order = {m: i for i, m in enumerate(METHOD_NAMES[m] for m in methods)}
    df = pd.DataFrame(out)
    df["_o"] = df["method"].map(order)
    cond_order = {c: i for i, c in enumerate(s["condition"].unique())}
    df["_c"] = df["gap"].map(cond_order)
    df = df.sort_values(["_c", "_o"]).drop(columns=["_o", "_c"]).set_index(["gap", "method"])
    return _save(df, f"r6_{dataset}_{unit}")


def r6_shrinkage(dataset: str, unit: str = "day") -> pd.DataFrame:
    """Signed bias of CV and TBR, within-gap SD ratio, and gap RMSE: the shrinkage check."""
    s = pd.read_csv(OUT / f"r6_{dataset}_{unit}_summary.csv")
    s = s[s["method"].isin(PAPER_METHODS + ["ou_bridge", "ou_bridge_mi"])]
    rows = []
    for _, r in s.iterrows():
        rows.append({
            "gap": r["condition"], "method": METHOD_NAMES[r["method"]],
            "bias CV (pp)": _ci(r["err_cv"], r["err_cv_lo"], r["err_cv_hi"]),
            "bias TBR<70 (pp)": _ci(r["err_tbr70"], r["err_tbr70_lo"], r["err_tbr70_hi"]),
            "bias TBR<54 (pp)": _ci(r["err_tbr54"], r["err_tbr54_lo"], r["err_tbr54_hi"]),
            "within-gap SD / true SD": _ci(r.get("sd_ratio", np.nan), r.get("sd_ratio_lo", np.nan),
                                           r.get("sd_ratio_hi", np.nan)),
            "within-gap RMSE (mg/dL)": _ci(r.get("gap_rmse", np.nan), r.get("gap_rmse_lo", np.nan),
                                           r.get("gap_rmse_hi", np.nan)),
        })
    df = pd.DataFrame(rows)
    m_order = {METHOD_NAMES[m]: i for i, m in enumerate(R6_METHODS)}
    c_order = {c: i for i, c in enumerate(s["condition"].unique())}
    df = (df.assign(_c=df["gap"].map(c_order), _m=df["method"].map(m_order))
          .sort_values(["_c", "_m"]).drop(columns=["_c", "_m"]))
    return _save(df.set_index(["gap", "method"]), f"r6_{dataset}_{unit}_shrinkage")


# ---------------------------------------------------------------------------
# R7
# ---------------------------------------------------------------------------

def r7_tables() -> dict:
    """Phase table, reference Delta, and |Delta_hat - Delta| per support (own / common)."""
    con = pd.read_csv(OUT / "r7_contrasts.csv")
    con = con[con["method"] != "reference"]          # the reference against itself: error 0
    summary = json.loads((OUT / "r7_summary.json").read_text())
    phases = pd.read_csv(OUT / "r7_phase_table.csv")
    seeds = sorted(con["seed"].unique())
    s0 = seeds[0]
    labels = dict(ENDPOINT_LABELS, glucodensity="glucodensity contrast, L2 norm (mg/dL)")
    order = [METHOD_NAMES[m] for m in R7_METHODS]

    ref = con[(con["seed"] == s0) & (con["method"] == "observed_only")
              & (con["support"] == "own coverage")].set_index("endpoint")
    delta = pd.DataFrame({
        "Delta = RT-CGM - control (reference)": [
            _ci(r["delta_reference"], r["delta_reference_ci_low"], r["delta_reference_ci_high"])
            for _, r in ref.iterrows()]}, index=[labels[k] for k in ref.index])

    out = {"phases": _save(phases.set_index(["phase", "arm"]), "r7_phases"),
           "summary": summary, "delta": _save(delta, "r7_delta_reference"), "seeds": seeds}
    for support in ("own coverage", "common support"):
        c = con[con["support"] == support]
        tag = support.replace(" ", "_")
        err, dhat = {}, {}
        for m, g in c[c["seed"] == s0].groupby("method"):
            g = g.set_index("endpoint")
            err[METHOD_NAMES[m]] = pd.Series(
                {labels[k]: _ci(r["abs_error"], r["abs_error_ci_low"], r["abs_error_ci_high"])
                 for k, r in g.iterrows()})
            g = g.drop(index="glucodensity")
            dhat[METHOD_NAMES[m]] = pd.Series(
                {labels[k]: _ci(r["delta_hat"], r["delta_hat_ci_low"], r["delta_hat_ci_high"])
                 for k, r in g.iterrows()})
        rows_order = [labels[k] for k in list(ENDPOINT_LABELS) + ["glucodensity"]]
        err = pd.DataFrame(err).reindex(rows_order)[[o for o in order if o in err]]
        dhat = pd.DataFrame(dhat).reindex([r for r in rows_order if r in
                                           pd.DataFrame(dhat).index])[[o for o in order if o in dhat]]
        signed = {}
        if "signed_error" in c.columns:
            for m, g in c[c["seed"] == s0].groupby("method"):
                g = g.set_index("endpoint").drop(index="glucodensity")
                signed[METHOD_NAMES[m]] = pd.Series(
                    {labels[k]: _ci(r["signed_error"], r["signed_error_ci_low"],
                                    r["signed_error_ci_high"]) for k, r in g.iterrows()})
            signed = pd.DataFrame(signed).reindex(dhat.index)[[o for o in order if o in signed]]
            out[f"signed_error|{support}"] = _save(signed, f"r7_signed_error_seed{s0}_{tag}")
        across = (c.groupby(["endpoint", "method"])["abs_error"].agg(["mean", "std"]).reset_index())
        across["value"] = [f"{m:.3f} ({s:.3f})" for m, s in zip(across["mean"], across["std"])]
        across = across.pivot(index="endpoint", columns="method", values="value")
        across.index = [labels[k] for k in across.index]
        across = across.rename(columns=METHOD_NAMES)
        across = across.reindex(rows_order)[[o for o in order if o in across.columns]]
        out[f"abs_error|{support}"] = _save(err, f"r7_abs_error_seed{s0}_{tag}")
        out[f"delta_hat|{support}"] = _save(dhat, f"r7_delta_hat_seed{s0}_{tag}")
        out[f"across_seeds|{support}"] = _save(across, f"r7_abs_error_across_seeds_{tag}")
    return out


# ---------------------------------------------------------------------------
# B: bootstrap CIs and seeds
# ---------------------------------------------------------------------------

ORDER = ["linear_interp", "twi", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
         "residual_only", "residual_hard_cluster", "residual_soft_moe"]


def rmse_overall_ci(boot: dict) -> pd.DataFrame:
    """tab:rmse_overall with 95% participant-bootstrap intervals; boot[(ds, scheme)]."""
    cols = {}
    for (ds, scheme), b in boot.items():
        r = b["rmse"][b["rmse"]["band"] == "overall"].set_index("method")
        cols[(COHORTS[ds], scheme)] = {m: _ci(r.loc[m, "estimate"], r.loc[m, "ci_low"],
                                              r.loc[m, "ci_high"], 3)
                                       for m in ORDER if m in r.index}
    df = pd.DataFrame(cols).reindex(ORDER).dropna(how="all")
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return _save(df, "rmse_overall_ci")


def paired_ci(boot: dict, minus: str) -> pd.DataFrame:
    cols = {}
    for (ds, scheme), b in boot.items():
        d = b["diff"]
        d = d[(d["band"] == "overall") & (d["minus"] == minus)].set_index("method")
        cols[(COHORTS[ds], scheme)] = {m: _ci(d.loc[m, "estimate"], d.loc[m, "ci_low"],
                                              d.loc[m, "ci_high"], 3)
                                       for m in ORDER if m in d.index}
    df = pd.DataFrame(cols).reindex([m for m in ORDER if m != minus]).dropna(how="all")
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.index = [f"{m} - {minus}" for m in df.index]
    return _save(df, f"paired_minus_{minus}")


def routing_ci(boot: dict, scheme: str = "gap") -> pd.DataFrame:
    """tab:routing: RMSE per band with CI, plus the routing contrasts with CI."""
    blocks = []
    for ds in COHORTS:
        if (ds, scheme) not in boot:
            continue
        b = boot[(ds, scheme)]
        bands = [x for x in b["rmse"]["band"].unique()]
        r = b["rmse"].set_index(["method", "band"])
        rows = {}
        for fam, ms in (("MICE step", ["pooled", "hard_cluster", "soft_moe"]),
                        ("residual pipeline", ["residual_only", "residual_hard_cluster",
                                               "residual_soft_moe"])):
            for lab, m in zip(("none", "hard", "soft"), ms):
                rows[(COHORTS[ds], fam, lab)] = {
                    band: _ci(r.loc[(m, band), "estimate"], r.loc[(m, band), "ci_low"],
                              r.loc[(m, band), "ci_high"]) for band in bands}
        rt = b["routing"].set_index(["family", "contrast", "band"])
        for fam in ("MICE step", "residual pipeline"):
            for con in ("hard - none", "soft - none"):
                rows[(COHORTS[ds], fam, con)] = {
                    band: _ci(rt.loc[(fam, con, band), "estimate"],
                              rt.loc[(fam, con, band), "ci_low"],
                              rt.loc[(fam, con, band), "ci_high"], 3) for band in bands}
        blocks.append(pd.DataFrame(rows).T)
    df = pd.concat(blocks)
    df.index.names = ["cohort", "what is routed", "row"]
    return _save(df, f"routing_ci_{scheme}")


def seed_overview(dataset: str, scheme: str, seeds) -> dict:
    from src.robustness import seed_tables
    t = seed_tables(dataset, scheme, seeds)
    s = t["summary"].xs("overall", level="band").reindex(ORDER).dropna(how="all")
    s = s.assign(**{"mean (SD) over seeds": [f"{a:.3f} ({b:.3f})" for a, b in zip(s["mean"], s["sd"])],
                    "range": [f"{a:.3f} - {b:.3f}" for a, b in zip(s["min"], s["max"])]})
    s = s[["mean (SD) over seeds", "range", "n_seeds"]]
    p = t["paired"]
    p = p[p["band"] == "overall"].set_index("contrast")
    p = p.assign(**{"mean (SD) over seeds": [f"{a:+.3f} ({b:.3f})" for a, b in zip(p["mean"], p["sd"])],
                    "seeds below 0": [f"{a}/{b}" for a, b in zip(p["n_negative"], p["n_seeds"])]})
    p = p[["mean (SD) over seeds", "seeds below 0"]]
    from src.feature_engineering import GAP_BANDS
    band_order = [b for _, b in GAP_BANDS] + ["overall"]
    bands = t["paired"].pivot(index="contrast", columns="band", values="mean")
    bands = bands[[b for b in band_order if b in bands.columns]]
    sds = t["paired"].pivot(index="contrast", columns="band", values="sd")[bands.columns]
    by_band = bands.round(3).astype(str) + " (" + sds.round(3).astype(str) + ")"
    tag = f"{dataset}_{scheme}"
    return {"rmse": _save(s, f"seeds_rmse_{tag}"), "paired": _save(p, f"seeds_paired_{tag}"),
            "paired_by_band": _save(by_band, f"seeds_paired_by_band_{tag}"),
            "best": t["best_overall_counts"], "per_seed": t["per_seed"]}


def traintest_table() -> pd.DataFrame:
    """Out-of-fold vs in-sample RMSE on the same primary-seed cells, with paired CI."""
    from src.robustness import PRIMARY_SEED
    from src.glucometrics import cluster_weights, weighted_rmse_ci
    tt = pd.concat([pd.read_csv(f) for f in sorted(ROB.glob("traintest_sums_*.csv.gz"))],
                   ignore_index=True)
    rows = []
    for (ds, scheme), g in tt.groupby(["dataset", "scheme"]):
        ins = pd.read_csv(ROB / f"sums_{ds}_{scheme}_seed{PRIMARY_SEED}.csv.gz")
        for m in [x for x in PAPER_METHODS if x != "linear_interp"]:
            a = g[(g["method"] == f"{m} (out-of-fold)") & (g["band"] == "overall")].set_index("PtID")
            b = ins[(ins["method"] == m) & (ins["band"] == "overall")].set_index("PtID")
            pts = a.index.intersection(b.index)
            W = cluster_weights(len(pts), seed=0)
            n = a.loc[pts, "n"].to_numpy(float)
            oof = weighted_rmse_ci(a.loc[pts, "sse"].to_numpy(float), n, W)
            insm = weighted_rmse_ci(b.loc[pts, "sse"].to_numpy(float), n, W)
            dif = weighted_rmse_ci(a.loc[pts, "sse"].to_numpy(float), n, W,
                                   sse_ref=b.loc[pts, "sse"].to_numpy(float))
            rows.append({"cohort": COHORTS[ds], "masking": scheme, "method": METHOD_NAMES[m],
                         "in-sample": _ci(insm["estimate"], insm["ci_low"], insm["ci_high"], 3),
                         "out-of-fold (5-fold)": _ci(oof["estimate"], oof["ci_low"], oof["ci_high"], 3),
                         "out-of-fold - in-sample": _ci(dif["estimate"], dif["ci_low"], dif["ci_high"], 3)})
    return _save(pd.DataFrame(rows).set_index(["cohort", "masking", "method"]), "traintest")


# ---------------------------------------------------------------------------
# C: simulation table
# ---------------------------------------------------------------------------

def homoskedastic_table(path: Path) -> pd.DataFrame:
    """Every sigma x level, RMSE = sqrt(MSE), with naive MICE and k-means agreement."""
    d = pd.DataFrame(json.loads(path.read_text())["results"])
    out = pd.DataFrame({
        "sigma": d["sigma"], "DWT level J": d["level"],
        "interp (lin)": np.sqrt(d["linear_interp_linear"]),
        "naive MICE (lin)": np.sqrt(d["naive_mice_linear"]),
        "LG-MICE (lin)": np.sqrt(d["mice_linear"]),
        "interp (quad)": np.sqrt(d["linear_interp_quadratic"]),
        "naive MICE (quad)": np.sqrt(d["naive_mice_quadratic"]),
        "LG-MICE (quad)": np.sqrt(d["mice_quadratic"]),
        "k-means ARI": d["kmeans_ari"], "k-means misassigned": d["kmeans_misclassified"],
    }).sort_values(["sigma", "DWT level J"]).set_index(["sigma", "DWT level J"])
    tag = f"{path.parent.name}_{path.stem}" if path.parent.name == "seed42" else path.stem
    return _save(out.round(4), f"sim_{tag}")


def homoskedastic_best(table: pd.DataFrame) -> pd.DataFrame:
    """The draft's tab:sim_homo layout: LG-MICE at its best level, per sigma."""
    rows = []
    for sigma, g in table.groupby(level="sigma"):
        g = g.droplevel("sigma")
        r = {"sigma": sigma}
        for grp in ("lin", "quad"):
            j = g[f"LG-MICE ({grp})"].idxmin()
            r[f"interp ({grp})"] = g[f"interp ({grp})"].iloc[0]
            r[f"naive MICE ({grp})"] = g[f"naive MICE ({grp})"].iloc[0]
            r[f"LG-MICE best ({grp})"] = f"{g.loc[j, f'LG-MICE ({grp})']:.4f} ({j})"
            r[f"gain vs naive ({grp}, %)"] = round(
                100 * (1 - g.loc[j, f"LG-MICE ({grp})"] / g[f"naive MICE ({grp})"].iloc[0]), 1)
        rows.append(r)
    return pd.DataFrame(rows).set_index("sigma")
