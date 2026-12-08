"""Result tables and the numbers quoted in the text."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.features import GAP_BANDS
from src.metrics import (DEFAULT_B, ENDPOINT_LABELS, cluster_weights, stratified_cluster_weights,
                         weighted_rmse_ci)
from src.paths import RESULTS, ROBUSTNESS, TABLES
from src.robustness import (PRIMARY_SEED, SCHEMES, bootstrap_tables, load_sums, seed_tables)

COHORTS = {"dataset_1": "Dataset 1", "dataset_2": "Dataset 2"}


ORDER = ["linear_interp", "twi", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
         "residual_only", "residual_hard_cluster", "residual_soft_moe"]


# The eight imputers other than TWI, in the order of the tables.
PAPER_METHODS = ["linear_interp", "pooled", "hard_cluster", "soft_moe", "covariate_mice",
                 "residual_only", "residual_hard_cluster", "residual_soft_moe"]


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
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv")
    return df


def seed_overview(dataset: str, scheme: str, seeds) -> dict:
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
    tt = pd.concat([pd.read_csv(f) for f in sorted(ROBUSTNESS.glob("traintest_sums_*.csv.gz"))],
                   ignore_index=True)
    rows = []
    for (ds, scheme), g in tt.groupby(["dataset", "scheme"]):
        ins = pd.read_csv(ROBUSTNESS / f"sums_{ds}_{scheme}_seed{PRIMARY_SEED}.csv.gz")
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


NAME = {"observed_only": "Unfilled", "linear_interp": "Interpolation", "residual_only": "PR",
        "ou_bridge": "Sampled PR", "pooled": "PR+CE", "covariate_mice": "PR+CE-x",
        "hard_cluster": "PR+CE-h", "soft_moe": "PR+CE-s", "residual_hard_cluster": "PR-h",
        "residual_soft_moe": "PR-s", "twi": "TWI",
        "linear_interp_26w": "Interpolation (26-week window)",
        "residual_only_26w": "PR (26-week window)"}


_PAT = re.compile(r"\b(" + "|".join(sorted(map(re.escape, NAME), key=len, reverse=True)) + r")\b")


def rn(text: str) -> str:
    """Rename every method identifier inside a string."""
    return _PAT.sub(lambda m: NAME[m.group(1)], str(text))


CE_ORDER = ["pooled", "hard_cluster", "soft_moe", "covariate_mice"]


SCHEME_LABEL = {"bernoulli": "Bernoulli", "gap": "gap-realistic"}


def ci(est, lo, hi, d=2) -> str:
    return f"\\ci{{{est:.{d}f}}}{{{lo:.{d}f}}}{{{hi:.{d}f}}}"


def _write(name: str, body: str) -> str:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text(body)
    return body


def _table(label, caption, colspec, header_lines, rows, note=None) -> str:
    out = ["\\begin{table}[H]", "\\centering\\small",
           f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
    out += header_lines + ["\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
    if note:
        out.append(note)
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def tab_rmse_overall(boot: dict) -> str:
    """Pooled RMSE by method, masking scheme and cohort."""
    cols = [(ds, sc) for ds in COHORTS for sc in ("bernoulli", "gap")]
    rows = []
    for m in ORDER:
        cells = []
        for key in cols:
            r = boot[key]["rmse"]
            r = r[(r["band"] == "overall") & (r["method"] == m)].iloc[0]
            cells.append(ci(r["estimate"], r["ci_low"], r["ci_high"], 3))
        rows.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    head = ["& \\multicolumn{2}{c}{Dataset 1} & \\multicolumn{2}{c}{Dataset 2} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
            "Method & Bernoulli & gap-realistic & Bernoulli & gap-realistic \\\\"]
    return _write("tab_rmse_overall", _table(
        "tab:rmse_overall",
        "Pooled RMSE (mg/dL) on the masked readings, seed 0, with 95\\% participant-bootstrap "
        "intervals (B = 200).",
        "@{}lcccc@{}", head, rows))


def ablation_numbers() -> pd.DataFrame:
    """Pooled RMSE of the four chained-equations variants, raw vs residual scale, seed 0."""
    rows = []
    for ds in COHORTS:
        for sc in ("bernoulli", "gap"):
            raw = pd.read_csv(ROBUSTNESS / f"sums_raw_{ds}_{sc}_seed0.csv.gz")
            res = pd.read_csv(ROBUSTNESS / f"sums_{ds}_{sc}_seed0.csv.gz")
            for space, d in (("raw", raw), ("residual", res)):
                g = d[d["band"] == "overall"].groupby("method")[["sse", "n"]].sum()
                for m in CE_ORDER + ["linear_interp"]:
                    rows.append({"dataset": ds, "scheme": sc, "space": space, "method": m,
                                 "rmse": float(np.sqrt(g.loc[m, "sse"] / g.loc[m, "n"])),
                                 "cells": int(g.loc[m, "n"])})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "ablation_seed0.csv", index=False)
    return out


def tab_ablation() -> str:
    a = ablation_numbers().set_index(["dataset", "scheme", "space", "method"])
    cols = [(ds, sc, sp) for ds in COHORTS for sc in ("bernoulli", "gap") for sp in ("raw", "residual")]
    rows = []
    for m in CE_ORDER:
        rows.append(f"{NAME[m]} & " + " & ".join(
            f"{a.loc[(ds, sc, sp, m), 'rmse']:.3f}" for ds, sc, sp in cols) + " \\\\")
    li = " / ".join(f"{a.loc[(ds, sc, 'raw', 'linear_interp'), 'rmse']:.3f}"
                    for ds in COHORTS for sc in ("bernoulli", "gap"))
    def drop(ds, sc):
        return (int(a.loc[(ds, sc, "residual", "pooled"), "cells"]
                    - a.loc[(ds, sc, "raw", "pooled"), "cells"]),
                int(a.loc[(ds, sc, "residual", "pooled"), "cells"]))
    d1b, d1g, d2b, d2g = drop("dataset_1", "bernoulli"), drop("dataset_1", "gap"),         drop("dataset_2", "bernoulli"), drop("dataset_2", "gap")
    cap = ("Ablation, seed 0. RMSE (mg/dL) of the chained-equations variants when the imputer "
           "models raw glucose (raw) or the residual of the structural surface (resid.). "
           "Identical masks, routing and participants within each column pair. PR and PR-h/-s "
           "have no raw-scale counterpart, being defined by the transform; Interpolation is "
           f"unaffected by it (Dataset 1 Bernoulli/gap, Dataset 2 Bernoulli/gap: {li}). "
           "In raw space a few cells receive no prediction and are dropped from scoring "
           f"(Dataset 1: {d1b[0]} of {d1b[1]:,} Bernoulli and {d1g[0]} of {d1g[1]:,} gap cells; "
           f"Dataset 2: {d2b[0]} of {d2b[1]:,} and {d2g[0]} of {d2g[1]:,}); "
           "residual space scores every cell. In the raw-scale columns the rows are the same "
           "chained-equations fits without the residual transform, labelled by the "
           "residual-scale name of the variant.")
    head = ["& \\multicolumn{4}{c}{Dataset 1} & \\multicolumn{4}{c}{Dataset 2} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
            "& \\multicolumn{2}{c}{Bernoulli} & \\multicolumn{2}{c}{gap} & "
            "\\multicolumn{2}{c}{Bernoulli} & \\multicolumn{2}{c}{gap} \\\\",
            "Method & raw & resid. & raw & resid. & raw & resid. & raw & resid. \\\\"]
    return _write("tab_ablation", _table("tab:ablation", cap, "@{}lcccccccc@{}", head, rows))


def _minus(t: str) -> str:
    return t.replace(" - ", " $-$ ")


def _msd(t: str) -> str:
    """'1.254 (2.05)' -> '1.25 (2.05)'."""
    a, b = re.findall(r"-?\d+\.?\d*", t)
    return f"{float(a):.2f} ({float(b):.2f})"


def tab_seeds(seeds=range(10)) -> tuple[str, str]:
    """tab:seeds (RMSE and paired contrasts over seeds) and tab:seeds-bands."""
    blocks = {}
    for ds in COHORTS:
        for sc in ("bernoulli", "gap"):
            blocks[(ds, sc)] = seed_overview(ds, sc, seeds)
    # tab:seeds -- mean (SD) over seeds and range, per method; then paired contrasts
    rows = []
    for m in ORDER:
        if m == "twi":
            continue
        cells = []
        for key in blocks:
            r = blocks[key]["rmse"]
            cells.append(r.loc[m, "mean (SD) over seeds"] if m in r.index else "--")
        rows.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{5}{@{}l}{\\emph{Paired difference in RMSE, mean (SD) over seeds "
                "[seeds below 0]}} \\\\")
    contrasts = ["linear_interp - residual_only", "pooled - residual_only",
                 "covariate_mice - residual_only", "hard_cluster - residual_only",
                 "soft_moe - residual_only", "residual_hard_cluster - residual_only",
                 "residual_soft_moe - residual_only"]
    for c in contrasts:
        cells = []
        for key in blocks:
            p = blocks[key]["paired"]
            cells.append(f"{p.loc[c, 'mean (SD) over seeds']} [{p.loc[c, 'seeds below 0']}]"
                         if c in p.index else "--")
        rows.append(f"{_minus(rn(c))} & " + " & ".join(cells) + " \\\\")
    head = ["& \\multicolumn{2}{c}{Dataset 1} & \\multicolumn{2}{c}{Dataset 2} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
            "Method & Bernoulli & gap-realistic & Bernoulli & gap-realistic \\\\"]
    t1 = _write("tab_seeds", _table(
        "tab:seeds",
        "Replication over ten masking seeds (0--9). Pooled RMSE (mg/dL), mean (SD) over seeds. "
        "The seed drives the masking, the mixture fit, the chained equations and the "
        "cross-fitting folds. Contrasts are method minus PR; in brackets, the number of seeds "
        "in which the contrast is below 0.",
        "@{}lcccc@{}", head, rows))
    # tab:seeds-bands -- gap masking, Interpolation minus PR (and CE contrasts) per band
    bands = [b for _, b in GAP_BANDS] + ["overall"]
    out = []
    for ds, name in COHORTS.items():
        pb = blocks[(ds, "gap")]["paired_by_band"]
        out.append(f"\\multicolumn{{{len(bands) + 1}}}{{@{{}}l}}{{\\emph{{{name}, gap-realistic "
                   f"masking}}}} \\\\")
        for c in ["linear_interp - residual_only", "pooled - residual_only",
                  "residual_hard_cluster - residual_only", "residual_soft_moe - residual_only"]:
            if c in pb.index:
                out.append(f"{_minus(rn(c))} & " + " & ".join(
                    _msd(pb.loc[c, b]) if b in pb.columns else "--" for b in bands) + " \\\\")
        out.append("\\addlinespace")
    head = ["Contrast & " + " & ".join(b.replace("&", "\\&").replace(">", "$>$") for b in bands)
            + " \\\\"]
    t2 = _write("tab_seeds_bands", _table(
        "tab:seeds-bands",
        "Paired difference in RMSE (mg/dL) by masked-run length band, gap-realistic masking, "
        "mean (SD) over seeds 0--9. A positive value means the second method (PR) is better. "
        "A band empty in some seed (Dataset 1, $>$24\\,h, seed 5) is averaged over the seeds "
        "that populate it.",
        "@{}l" + "c" * len(bands) + "@{}", head, out))
    return t1, t2


def tab_traintest() -> str:
    t = traintest_table().reset_index()
    rows = []
    for (ds, sc), g in t.groupby(["cohort", "masking"], sort=False):
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{ds}, {SCHEME_LABEL.get(sc, sc)} "
                    f"masking}}}} \\\\")
        for _, r in g.iterrows():
            def conv(s):
                est, lo, hi = re.findall(r"-?\d+\.\d+", s)
                return ci(float(est), float(lo), float(hi), 3)
            rows.append(f"{rn(_old_name(r['method']))} & {conv(r['in-sample'])} & "
                        f"{conv(r['out-of-fold (5-fold)'])} & "
                        f"{conv(r['out-of-fold - in-sample'])} \\\\")
        rows.append("\\addlinespace")
    head = ["Method & in-sample & out-of-fold (5-fold) & out-of-fold $-$ in-sample \\\\"]
    return _write("tab_traintest", _table(
        "tab:traintest",
        "Participant-level train/test split. RMSE (mg/dL) with everything estimated across "
        "participants fitted on four folds and applied to the fifth (out-of-fold), against the "
        "in-sample value on the same masked cells; seed 0, 95\\% participant-bootstrap intervals.",
        "@{}lccc@{}", head, rows))


def _old_name(label: str) -> str:
    """Descriptive method names back to identifiers."""
    inv = {"pooled MICE": "pooled", "MICE, hard routing": "hard_cluster",
           "MICE, soft routing": "soft_moe", "MICE + covariate columns": "covariate_mice",
           "personalized reconstruction": "residual_only",
           "personalized, hard routing": "residual_hard_cluster",
           "personalized, soft routing": "residual_soft_moe",
           "linear interpolation": "linear_interp"}
    return inv.get(label, label)


def trial_rmse_table(seeds=(0, 1, 2), support="both PR and Interpolation") -> pd.DataFrame:
    """RMSE by arm at the masked readings, weeks 26-52."""
    per, boots = [], {}
    for sd in seeds:
        p = RESULTS / f"trial_rmse_sums_seed{sd}.csv.gz"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[d["support"] == support]
        wide = d.pivot_table(index=["PtID", "arm"], columns="method", values=["sse", "n"],
                             aggfunc="sum").fillna(0.0)
        arm = wide.index.get_level_values("arm").to_numpy()
        Wb = stratified_cluster_weights(arm, B=DEFAULT_B, seed=2024)
        si = wide[("sse", "linear_interp")].to_numpy()
        sp = wide[("sse", "residual_only")].to_numpy()
        n = np.minimum(wide[("n", "linear_interp")], wide[("n", "residual_only")]).to_numpy()
        for a in ("Control", "RT-CGM"):
            sel = arm == a
            w = Wb * sel
            with np.errstate(invalid="ignore", divide="ignore"):
                bi, bp = np.sqrt((w @ si) / (w @ n)), np.sqrt((w @ sp) / (w @ n))
            ei, ep = np.sqrt(si[sel].sum() / n[sel].sum()), np.sqrt(sp[sel].sum() / n[sel].sum())
            per.append({"seed": str(sd), "arm": a, "participants": int(sel.sum()),
                        "cells": int(n[sel].sum()), "interp": ei, "pr": ep, "diff": ei - ep})
            boots.setdefault(a, []).append((bi, bp))
    out = pd.DataFrame(per)
    rows = []
    for a, lst in boots.items():
        sub = out[(out["arm"] == a)]
        bi = np.mean([x[0] for x in lst], axis=0)
        bp = np.mean([x[1] for x in lst], axis=0)
        q = lambda v: (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975)))
        rows.append({"seed": "mean", "arm": a, "participants": int(sub["participants"].iloc[0]),
                     "cells": int(sub["cells"].mean()), "interp": sub["interp"].mean(),
                     "pr": sub["pr"].mean(), "diff": sub["diff"].mean(),
                     "interp_lo": q(bi)[0], "interp_hi": q(bi)[1], "pr_lo": q(bp)[0],
                     "pr_hi": q(bp)[1], "diff_lo": q(bi - bp)[0], "diff_hi": q(bi - bp)[1]})
    out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(TABLES / "trial_rmse_by_arm.csv", index=False)
    return out


def glucodensity_error_table(seeds=(0, 1, 2)) -> pd.DataFrame:
    """Error of the glucodensity contrast by method."""
    c = pd.read_csv(RESULTS / "trial_contrasts.csv")
    c = c[(c["endpoint"] == "glucodensity") & c["seed"].isin(seeds) & (c["method"] != "reference")]
    out = c.groupby(["support", "method"])["abs_error"].agg(["mean", "std", "min", "max", "count"])
    out.to_csv(TABLES / "trial_glucodensity_error.csv")
    return out


def tab_trial_extra(seeds=(0, 1, 2)) -> str:
    r = trial_rmse_table(seeds)
    g = glucodensity_error_table(seeds)
    m = r[r["seed"] == "mean"]
    rows = [r"\multicolumn{4}{@{}l}{\emph{(a) RMSE (mg/dL) at the masked readings, by arm, "
            "weeks 26--52; mean over masking seeds " + "--".join(map(str, (min(seeds), max(seeds))))
            + "}} \\\\"]
    for a in ("Control", "RT-CGM"):
        x = m[m["arm"] == a].iloc[0]
        rows.append(f"{a} ($n={int(x['participants'])}$) & "
                    f"{ci(x['interp'], x['interp_lo'], x['interp_hi'])} & "
                    f"{ci(x['pr'], x['pr_lo'], x['pr_hi'])} & "
                    f"{ci(x['diff'], x['diff_lo'], x['diff_hi'])} \\\\")
    rows.append(r"\addlinespace")
    rows.append(r"\multicolumn{4}{@{}l}{\emph{(b) Error of the glucodensity contrast, "
                "$L_2$ norm over quantile levels (mg/dL); mean (SD) over seeds "
                + "--".join(map(str, (min(seeds), max(seeds)))) + "}} \\\\")
    rows.append("Method & & common support & own coverage \\\\")
    for k in ["observed_only", "linear_interp", "pooled", "hard_cluster", "soft_moe",
              "covariate_mice", "residual_only", "residual_hard_cluster", "residual_soft_moe",
              "linear_interp_26w", "residual_only_26w"]:
        own, com = g.loc[("own coverage", k)], g.loc[("common support", k)]
        rows.append(f"{NAME[k]} & & {com['mean']:.2f} ({com['std']:.2f}) & "
                    f"{own['mean']:.2f} ({own['std']:.2f}) \\\\")
    head = ["& Interpolation & PR & Interpolation $-$ PR \\\\"]
    cap = ("Dataset 2, weeks 26--52 (both arms on RT-CGM), arm-specific gap-realistic masking. "
           "(a) RMSE of Interpolation and PR on the masked readings that both fill (seven-day "
           r"windows), by arm, and their paired difference (positive: PR better); 95\% "
           "intervals resample participants within arm (B = 200). (b) Error of the "
           r"glucodensity contrast between arms, $\|\hat\Delta_Q-\Delta_Q\|_2$, for every "
           "method, scored on the cells all methods fill (common support) and on each method's "
           "own coverage. Unfilled: the readings left after masking.")
    return _write("tab_trial_extra", _table("tab:trial-extra", cap, "@{}lccc@{}", head, rows))


TRIAL_COLUMNS = ["observed_only", "linear_interp", "pooled", "residual_only",
                 "linear_interp_26w", "residual_only_26w"]
TRIAL_ENDPOINTS = ["mean", "cv", "tir", "tbr70", "tbr54", "tar180", "tar250"]


def tab_trial(seed: int = 0) -> str:
    c = pd.read_csv(RESULTS / "trial_contrasts.csv")
    c = c[(c["seed"] == seed) & (c["endpoint"] != "glucodensity")]
    com = c[c["support"] == "common support"].set_index(["method", "endpoint"])
    own = c[c["support"] == "own coverage"].set_index(["method", "endpoint"])

    def err(t, m, k):
        r = t.loc[(m, k)]
        return ci(r["signed_error"], r["signed_error_ci_low"], r["signed_error_ci_high"])

    head = ["Endpoint & Reference $\\Delta$ & Observed only & Interp. & Pooled MICE & "
            "Personalized & Interp.\\ (26 wk) & Personalized (26 wk) \\\\"]
    rows = ["\\multicolumn{8}{@{}l}{\\emph{Common support}} \\\\"]
    for k in TRIAL_ENDPOINTS:
        r = com.loc[("observed_only", k)]
        ref = ci(r["delta_reference"], r["delta_reference_ci_low"], r["delta_reference_ci_high"])
        rows.append(f"{ENDPOINT_LABELS[k]} & {ref} & "
                    + " & ".join(err(com, m, k) for m in TRIAL_COLUMNS) + " \\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{8}{@{}l}{\\emph{Own coverage}} \\\\")
    for k in TRIAL_ENDPOINTS:
        rows.append(f"{ENDPOINT_LABELS[k]} & & & & & & {err(own, 'linear_interp_26w', k)} & "
                    f"{err(own, 'residual_only_26w', k)} \\\\")
    body = _table("tab:trial", "Preservation of the between-arm contrast (RT-CGM $-$ control), "
                  "Dataset 2, weeks 26--52: reference contrast and signed errors.",
                  "@{}lccccccc@{}", head, rows)
    return _write("tab_trial", body.replace("%", "\\%"))


def _biomarker_numbers(ds: str) -> dict:
    out = {}
    methods = ["observed_only", "linear_interp", "residual_only", "ou_bridge", "ou_bridge_mi"]
    day = pd.read_csv(RESULTS / f"biomarkers_{ds}_day.csv")
    week = pd.read_csv(RESULTS / f"biomarkers_{ds}_week.csv")
    for unit in ("day", "week"):
        summ = pd.read_csv(RESULTS / f"biomarkers_{ds}_{unit}_summary.csv")
        out[f"w2_overall_{unit}"] = summ[summ["condition"] == "overall"].set_index("method")["w2"].round(2).to_dict()
    for unit, frame, cond in (("day", day, "1 h"), ("day", day, "4 h"), ("day", day, "16 h"),
                              ("week", week, "72 h")):
        s = frame[frame["condition"] == cond]
        for col in ("err_cv", "err_tbr70"):
            out[f"signed_{col[4:]}_error_{cond}"] = s.groupby("method")[col].mean()[methods[1:]].to_dict()
    for unit, frame in (("day", day), ("week", week)):
        g = frame.groupby(["condition", "method"])[["gap_sd_pred", "gap_sd_ref"]].sum()
        ratio = (g["gap_sd_pred"] / g["gap_sd_ref"]).unstack("method")
        out[f"within_gap_sd_ratio_by_condition_{unit}"] = ratio.round(3).to_dict()
    for unit in ("day", "week"):
        e = json.loads((RESULTS / f"biomarkers_{ds}_{unit}_eligibility.json").read_text())
        out[f"eligibility_{unit}"] = {k: e[k] for k in (
            "units_used", "participants_used", "unit_conditions_not_routing_eligible",
            "unit_conditions_total")}
    return out


def _mask_numbers(ds: str) -> dict:
    out = {}
    for sc in ("bernoulli", "gap"):
        s = load_sums(ds, sc, 0, with_twi=False)
        s = s[s["method"] == "residual_only"]
        n = s.groupby("band")["n"].sum()
        out[sc] = {"participants": int(s["PtID"].nunique()), "scored_cells": int(n["overall"]),
                   "cells_by_band": n.drop("overall").to_dict(),
                   "pct_cells_by_band": (100 * n.drop("overall") / n["overall"]).round(1).to_dict()}
        b = bootstrap_tables(ds, sc)
        d = b["diff"]
        d = d[(d["method"] == "residual_only") & (d["minus"] == "linear_interp")
              & (d["band"] == "overall")].iloc[0]
        out[sc]["interpolation_minus_PR_seed0"] = [-d["estimate"], -d["ci_high"], -d["ci_low"]]
    return out


def text_numbers() -> None:
    out = {ds: {"masking": _mask_numbers(ds), "biomarkers": _biomarker_numbers(ds)} for ds in COHORTS}
    out["trial"] = json.loads((RESULTS / "trial_summary.json").read_text())
    (RESULTS / "text_numbers.json").write_text(json.dumps(out, indent=1, default=float))


def all_tables() -> None:
    """Every result table; needs the results of both datasets."""
    boot = {(ds, sc): bootstrap_tables(ds, sc) for ds in COHORTS for sc in SCHEMES}
    tab_rmse_overall(boot)
    tab_ablation()
    tab_seeds()
    tab_traintest()
    tab_trial_extra()
    tab_trial()
    text_numbers()
