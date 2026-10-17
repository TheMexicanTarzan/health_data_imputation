"""
Figures for the revision: Fig 1 (the missingness problem), Fig 4 (R6,
glucodensity preservation), Fig 5 (R7, trial contrast) and the gap-band RMSE
figures with bootstrap intervals.

One encoding is used across every figure so a method reads the same
everywhere: the reference is primary ink, observed-only is muted gray,
personalized reconstruction (``residual_only``) blue, linear interpolation
orange, pooled MICE aqua; the OU-bridge draws are the personalized
reconstruction's stochastic version and share its blue, drawn dotted with
hollow markers. Every series also carries its own marker and line style, so
identity never rests on colour alone. Three hues is the most this palette
separates when every pair of series can meet (``validate_palette.js --pairs
all``), which is why the bridge shares a hue rather than taking a fourth.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "output_revisions"
FIG = REPO_ROOT / "figs_rev"

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

STYLE = {
    "reference":        dict(color=INK, ls="-", marker=None, label="reference (true)"),
    "observed_only":    dict(color=MUTED, ls=(0, (1, 1.5)), marker="x", label="observed only"),
    "linear_interp":    dict(color=ORANGE, ls="--", marker="s", label="linear interpolation"),
    "residual_only":    dict(color=BLUE, ls="-", marker="o", label="personalized reconstruction"),
    "linear_interp_26w": dict(color=ORANGE, ls=(0, (6, 1.5, 1, 1.5)), marker="P",
                              label="linear interpolation, 26-week window"),
    "residual_only_26w": dict(color=BLUE, ls=(0, (6, 1.5, 1, 1.5)), marker="D",
                              label="personalized, 26-week window"),
    "pooled":           dict(color=AQUA, ls="-.", marker="^", label="pooled MICE"),
    "ou_bridge":        dict(color=BLUE, ls=":", marker="o", mfc="none",
                             label="personalized, OU-bridge draws"),
    "ou_bridge_mi":     dict(color=BLUE, ls=":", marker="P", mfc="none",
                             label="personalized, OU-bridge (draw mean)"),
}


# Routing and covariate variants are drawn thin, faint and unmarked in their
# family's hue: every method is on the figure, but the eye follows one line per
# family -- the variants overlap their family's main line almost everywhere.
VARIANTS = {
    "MICE variants (hard, soft routing; covariate columns)":
        (AQUA, ["hard_cluster", "soft_moe", "covariate_mice"]),
    "personalized variants (hard, soft routing)":
        (BLUE, ["residual_hard_cluster", "residual_soft_moe"]),
}
FAINT = dict(lw=0.8, alpha=0.5, zorder=1)


def _variant_handles():
    return [Line2D([], [], color=c, label=lab, **FAINT) for lab, (c, _) in VARIANTS.items()]


def setup():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "axes.titlelocation": "left", "axes.titlecolor": INK,
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 110,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def _clean(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    ax.tick_params(length=2.5)


def _panel_letter(ax, letter, y=1.04):
    ax.text(-0.02, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=INK, ha="right", va="bottom")


# ---------------------------------------------------------------------------
# Fig 1
# ---------------------------------------------------------------------------

def _episodes(df_raw):
    from src.feature_engineering import gap_length_distribution
    summ = gap_length_distribution(df_raw)
    return summ, summ.attrs["lengths"] * summ.attrs["minutes_per_step"]


def _example_days(df_raw, min_gap=24, max_gap=120):
    """
    One participant with a complete day (>= 99% observed) and, from the same
    record, a day holding a real dropout episode of 2-10 h plus at least two
    short ones. Deterministic: the first participant (by PtID) that has both.
    """
    vals = sorted((c for c in df_raw.columns if c.startswith("CGM_")), key=lambda c: int(c[4:]))
    X = df_raw[vals].to_numpy(float)
    frac = np.isfinite(X).mean(1)
    for pid in sorted(df_raw["PtID"].unique()):
        rows = np.flatnonzero(df_raw["PtID"].to_numpy() == pid)
        full = [r for r in rows if frac[r] >= 0.99]
        if not full:
            continue
        for r in rows:
            isn = ~np.isfinite(X[r])
            if not isn.any() or isn[0] or isn[-1]:
                continue
            ch = np.flatnonzero(np.diff(isn.astype(int))) + 1
            st = np.r_[0, ch]
            en = np.r_[ch, isn.size]
            ln = (en - st)[isn[st]]
            if (ln.max() >= min_gap) and (ln.max() <= max_gap) and (ln < 6).sum() >= 2:
                return pid, X[full[0]], X[r]
    return None


def fig1(path=None):
    """
    (a) A complete day against a day with real dropout, same participant.
    (b) Distribution of dropout-episode durations, both cohorts.
    (c) Share of episodes against share of missing time, by duration band.
    """
    from src.experiment_2_pipeline import DATASET_LOADERS, _quiet

    setup()
    data = {}
    with _quiet():
        for ds, name in (("dataset_1", "Dataset 1"), ("dataset_2", "Dataset 2")):
            df_raw, _ = DATASET_LOADERS[ds]()
            summ, minutes = _episodes(df_raw)
            data[name] = {"summary": summ, "minutes": minutes}
            if ds == "dataset_2":
                ex = _example_days(df_raw)
            del df_raw

    fig = plt.figure(figsize=(11.5, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.32)
    ax_a1 = fig.add_subplot(gs[0, 0:2])
    ax_a2 = fig.add_subplot(gs[1, 0:2], sharex=ax_a1, sharey=ax_a1)
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, 2])

    # (a)
    pid, full, gapped = ex
    hours = np.arange(288) / 12
    for ax, y, title in ((ax_a1, full, "a complete day (>= 99% of readings)"),
                         (ax_a2, gapped, "a day with real dropout, same participant")):
        ax.plot(hours, y, color=INK, lw=1.4)
        isn = ~np.isfinite(y)
        if isn.any():
            ch = np.flatnonzero(np.diff(isn.astype(int))) + 1
            st, en = np.r_[0, ch], np.r_[ch, isn.size]
            for s, e in zip(st[isn[st]], en[isn[st]]):
                ax.axvspan(hours[s] - 1 / 24, hours[min(e, 287)] - 1 / 24, color=ORANGE,
                           alpha=0.18, lw=0)
                mins = (e - s) * 5
                lab = f"{mins} min" if mins < 60 else f"{mins / 60:.1f} h"
                if mins >= 60:
                    ax.text((hours[s] + hours[min(e, 287)]) / 2, 0.97, lab,
                            transform=ax.get_xaxis_transform(), ha="center", va="top",
                            fontsize=8, color=INK2)
        ax.axhspan(70, 180, color=GRID, alpha=0.45, lw=0, zorder=0)
        ax.set_title(title, fontsize=9.5, color=INK2)
        ax.set_ylabel("glucose (mg/dL)")
        _clean(ax, grid_axis=None)
    ax_a2.set_xlabel("time of day (h, stored slot)")
    ax_a2.set_xlim(0, 24)
    ax_a2.set_xticks(range(0, 25, 4))
    ax_a2.legend(handles=[Patch(color=ORANGE, alpha=0.25, label="missing (real dropout)"),
                          Patch(color=GRID, alpha=0.8, label="70-180 mg/dL")],
                 loc="upper right", bbox_to_anchor=(1, -0.2), ncols=2, fontsize=8)
    _panel_letter(ax_a1, "a")
    ax_a1.text(1.0, 1.04, f"Dataset 2, participant {pid}", transform=ax_a1.transAxes,
               fontsize=8, color=MUTED, ha="right", va="bottom")

    # (b) ECDF of episode duration (by count) -- log scale, both cohorts.
    styles = {"Dataset 1": dict(color=INK, ls="-"), "Dataset 2": dict(color=INK2, ls="--")}
    for name, d in data.items():
        m = np.sort(d["minutes"])
        ax_b.step(m, np.arange(1, m.size + 1) / m.size * 100, where="post", lw=1.6,
                  label=f"{name} ({m.size:,} episodes)", **styles[name])
    ax_b.set_xscale("log")
    ax_b.set_xticks([5, 60, 360, 1440, 10080])
    ax_b.set_xticklabels(["5 min", "1 h", "6 h", "1 d", "1 wk"], fontsize=7.5)
    ax_b.xaxis.set_minor_locator(plt.NullLocator())
    ax_b.set_ylabel("% of episodes this short or shorter")
    ax_b.set_xlabel("episode duration")
    ax_b.set_title("dropout-episode durations", fontsize=9.5, color=INK2)
    ax_b.legend(loc="lower right", fontsize=7.5)
    ax_b.set_ylim(55, 100.5)
    _clean(ax_b, grid_axis="both")
    _panel_letter(ax_b, "b")

    # (c) share of episodes vs share of missing time, by band, both cohorts.
    bands = data["Dataset 1"]["summary"]["band"].tolist()
    x = np.arange(len(bands))
    w = 0.2
    for j, (name, d) in enumerate(data.items()):
        s = d["summary"]
        off = (j - 0.5) * 2 * w
        ax_c.bar(x + off - w / 2, s["pct_gaps"], w * 0.92, color=BLUE,
                 hatch=None if j == 0 else "////", edgecolor="white", lw=0.4)
        ax_c.bar(x + off + w / 2, s["pct_missing_time"], w * 0.92, color=ORANGE,
                 hatch=None if j == 0 else "////", edgecolor="white", lw=0.4)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([b.replace(" min", "\nmin").replace(" h", "\nh") for b in bands],
                         fontsize=7.2)
    ax_c.set_ylabel("% of cohort total")
    ax_c.set_xlabel("episode duration band")
    ax_c.set_title("episodes vs missing time", fontsize=9.5, color=INK2, pad=34)
    ax_c.legend(handles=[Patch(color=BLUE, label="% of episodes"),
                         Patch(color=ORANGE, label="% of missing time"),
                         Patch(facecolor="white", edgecolor=INK2, label="Dataset 1"),
                         Patch(facecolor="white", edgecolor=INK2, hatch="////",
                               label="Dataset 2")],
                fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    ax_c.set_ylim(0, 100)
    _clean(ax_c)
    _panel_letter(ax_c, "c", y=1.3)

    stats = {}
    for name, d in data.items():
        s = d["summary"].set_index("band")
        stats[name] = {
            "episodes": int(s["n_gaps"].sum()),
            "pct_single_reading": float(100 * (d["minutes"] <= 5).mean()),
            "pct_missing_time_ge_1h": float(s.loc[["1-3 h", "3-6 h", "6-24 h", ">24 h"],
                                                  "pct_missing_time"].sum()),
            "pct_episodes_ge_1h": float(s.loc[["1-3 h", "3-6 h", "6-24 h", ">24 h"],
                                              "pct_gaps"].sum()),
            "table": d["summary"].round(2).to_dict(orient="records"),
        }
    if path is not None:
        fig.savefig(path)
        (OUT / "fig1_stats.json").write_text(json.dumps(stats, indent=1))
    return fig, stats


# ---------------------------------------------------------------------------
# Fig 4 -- glucodensity preservation (R6)
# ---------------------------------------------------------------------------

R6_DURATIONS = ["1 h", "2 h", "4 h", "8 h", "16 h"]
R6_LINES = ["observed_only", "linear_interp", "residual_only", "pooled", "ou_bridge"]


def pick_example(npz, cond="8h", min_range=100.0):
    """
    The example day, chosen by rule rather than by eye: among round-0 days
    with this gap whose true values inside the gap span more than
    `min_range` mg/dL, the one whose personalized-reconstruction gap RMSE is
    the median of that set.
    """
    W, gap, R = npz[f"{cond}__W"], npz[f"{cond}__gap"], npz[f"{cond}__residual_only"]
    cand = []
    for i in range(len(W)):
        g = gap[i]
        if g.sum() < 0.9 * {"1h": 12, "2h": 24, "4h": 48, "8h": 96, "16h": 192}[cond]:
            continue
        t = W[i][g]
        if np.nanmax(t) - np.nanmin(t) < min_range:
            continue
        cand.append((np.sqrt(np.nanmean((R[i][g] - t) ** 2)), i))
    cand.sort()
    return cand[len(cand) // 2][1]


def _kde(x, grid, bw=None):
    x = x[np.isfinite(x)]
    bw = bw or 1.06 * x.std() * x.size ** (-1 / 5)
    z = (grid[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * z ** 2).sum(1) / (x.size * bw * np.sqrt(2 * np.pi))


def fig4(summaries: dict, example_npz: str, path=None, example_cond="8h"):
    """
    (a) An example day: truth, the gap, and each reconstruction.
    (b) That day's glucodensity under each method.
    (c) W2 to the reference glucodensity against gap duration, per cohort.
    (d) Absolute error in TIR, CV and TBR<70 against gap duration, per cohort.
    Points are means over days; bars are 95% participant-bootstrap intervals.
    """
    setup()
    z = np.load(example_npz, allow_pickle=True)
    i = pick_example(z, example_cond)
    ref, gap = z[f"{example_cond}__W"][i], z[f"{example_cond}__gap"][i]
    preds = {m: z[f"{example_cond}__{m}"][i] for m in ("linear_interp", "residual_only", "pooled")}
    preds["ou_bridge"] = z[f"{example_cond}__ou_draw0"][i]

    cohorts = list(summaries)
    fig = plt.figure(figsize=(12, 3.0 + 2.6 * len(cohorts)))
    gs = fig.add_gridspec(1 + len(cohorts), 4, height_ratios=[1.25] + [1] * len(cohorts),
                          hspace=0.62, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_b = fig.add_subplot(gs[0, 3])

    hours = np.arange(288) / 12
    gi = np.flatnonzero(gap)
    ax_a.axvspan(hours[gi[0]], hours[gi[-1]] + 1 / 12, color=GRID, alpha=0.6, lw=0)
    ax_a.text((hours[gi[0]] + hours[gi[-1]]) / 2, 0.98, "inserted gap (8 h)",
              transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=8,
              color=INK2)
    ax_a.plot(hours, np.where(gap, np.nan, ref), color=INK, lw=1.5, label="observed")
    ax_a.plot(hours[gi], ref[gi], color=INK, lw=1.0, ls=(0, (2, 1.5)), label="true (hidden)")
    for m, P in preds.items():
        st = STYLE[m]
        seg = np.r_[gi[0] - 1, gi, gi[-1] + 1]
        seg = seg[(seg >= 0) & (seg < 288)]
        ax_a.plot(hours[seg], np.where(np.isin(seg, gi), P[seg], ref[seg]), color=st["color"],
                  ls=st["ls"], lw=1.6, label=st["label"])
    ax_a.set_xlim(0, 24)
    ax_a.set_xticks(range(0, 25, 4))
    ax_a.set_xlabel("time of day (h, stored slot)")
    ax_a.set_ylabel("glucose (mg/dL)")
    ax_a.set_title("example day: truth, gapped, reconstructed", fontsize=9.5, color=INK2)
    ax_a.legend(ncols=3, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2))
    _clean(ax_a, grid_axis=None)
    _panel_letter(ax_a, "a")
    ax_a.text(1, 1.03, f"Dataset 1, participant {z[f'{example_cond}__PtID'][i]}",
              transform=ax_a.transAxes,
              ha="right", va="bottom", fontsize=8, color=MUTED)

    ok = np.isfinite(ref)
    grid = np.linspace(max(30, np.nanmin(ref) - 40), min(420, np.nanmax(ref) + 40), 300)
    days = {"reference": ref[ok], "observed_only": ref[ok & ~gap]}
    for m, P in preds.items():
        days[m] = np.where(gap, P, ref)[ok]
    bw = 1.06 * np.nanstd(ref[ok]) * ok.sum() ** (-1 / 5)
    for m, v in days.items():
        st = STYLE[m]
        ax_b.plot(grid, _kde(v, grid, bw), color=st["color"], ls=st["ls"],
                  lw=2.0 if m == "reference" else 1.4, label=st["label"])
    ax_b.axvspan(70, 180, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax_b.set_xlabel("glucose (mg/dL)")
    ax_b.set_ylabel("density")
    ax_b.set_yticks([])
    ax_b.set_title("glucodensity of that day", fontsize=9.5, color=INK2)
    _clean(ax_b, grid_axis=None)
    _panel_letter(ax_b, "b")

    xs = list(range(len(R6_DURATIONS))) + [len(R6_DURATIONS) + 0.7]
    xlabels = [d.replace(" ", "") for d in R6_DURATIONS] + ["emp."]
    panels = [("w2", "W$_2$ to reference (mg/dL)"), ("abs_tir", "|error| TIR (pp)"),
              ("abs_cv", "|error| CV (pp)"), ("abs_tbr70", "|error| TBR<70 (pp)")]
    for r, cohort in enumerate(cohorts):
        s = summaries[cohort].set_index(["condition", "method"])
        for c, (metric, ylabel) in enumerate(panels):
            ax = fig.add_subplot(gs[1 + r, c])
            conds = R6_DURATIONS + ["empirical"]
            for color, members in VARIANTS.values():
                for m in members:
                    y = np.array([s.loc[(cd, m), metric] for cd in conds])
                    ax.plot(xs[:-1], y[:-1], color=color, **FAINT)
                    ax.plot(xs[-1], y[-1], ls="none", marker="o", ms=2.5, color=color,
                            alpha=FAINT["alpha"])
            for k, m in enumerate(R6_LINES):
                st = STYLE[m]
                y = np.array([s.loc[(cd, m), metric] for cd in conds])
                lo = np.array([s.loc[(cd, m), f"{metric}_lo"] for cd in conds])
                hi = np.array([s.loc[(cd, m), f"{metric}_hi"] for cd in conds])
                dx = (k - 2) * 0.07
                ax.plot(np.array(xs[:-1]) + dx, y[:-1], color=st["color"], ls=st["ls"], lw=1.3,
                        marker=st["marker"], ms=4.2, mfc=st.get("mfc", st["color"]),
                        label=st["label"])
                ax.errorbar(np.array(xs) + dx, y, yerr=[y - lo, hi - y], fmt="none",
                            ecolor=st["color"], elinewidth=0.9, capsize=0)
                ax.plot(xs[-1] + dx, y[-1], ls="none", marker=st["marker"], ms=4.2,
                        color=st["color"], mfc=st.get("mfc", st["color"]))
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels, fontsize=7.5)
            ax.axvline(len(R6_DURATIONS) - 0.15, color=AXIS, lw=0.6)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_ylim(bottom=0)
            _clean(ax)
            if c == 0:
                _panel_letter(ax, "c" if r == 0 else "")
                ax.text(-0.42, 0.5, cohort, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=9.5, color=INK, fontweight="bold")
            if c == 1 and r == 0:
                _panel_letter(ax, "d")
            if r == len(cohorts) - 1:
                ax.set_xlabel("gap duration", fontsize=8)
    handles = [Line2D([], [], color=STYLE[m]["color"], ls=STYLE[m]["ls"],
                      marker=STYLE[m]["marker"], mfc=STYLE[m].get("mfc", STYLE[m]["color"]),
                      label=STYLE[m]["label"]) for m in R6_LINES] + _variant_handles()
    fig.legend(handles=handles, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.03),
               fontsize=8)
    if path is not None:
        fig.savefig(path)
    return fig, {"example_PtID": int(z[f"{example_cond}__PtID"][i]),
                 "example_day": int(z[f"{example_cond}__day"][i])}


# ---------------------------------------------------------------------------
# Fig 5 -- trial contrast (R7)
# ---------------------------------------------------------------------------

# Main lines of panel (c); the remaining 7-day imputers are drawn as variants.
R7_LINES = ["observed_only", "linear_interp", "pooled", "residual_only",
            "linear_interp_26w", "residual_only_26w"]
R7_ROWS = ["observed_only", "linear_interp", "pooled", "hard_cluster", "soft_moe",
           "covariate_mice", "residual_only", "residual_hard_cluster", "residual_soft_moe",
           "linear_interp_26w", "residual_only_26w"]
R7_ROW_LABELS = {
    "observed_only": "observed only", "linear_interp": "linear interpolation",
    "pooled": "pooled MICE", "hard_cluster": "MICE, hard routing",
    "soft_moe": "MICE, soft routing", "covariate_mice": "MICE + covariate columns",
    "residual_only": "personalized reconstruction",
    "residual_hard_cluster": "personalized, hard routing",
    "residual_soft_moe": "personalized, soft routing",
    "linear_interp_26w": "linear interpolation, 26 wk",
    "residual_only_26w": "personalized, 26 wk",
}
R7_ENDPOINTS = [("mean", "mean (mg/dL)"), ("cv", "CV (%)"), ("tir", "TIR (pp)"),
                ("tbr70", "TBR<70 (pp)"), ("tbr54", "TBR<54 (pp)"), ("tar180", "TAR>180 (pp)"),
                ("tar250", "TAR>250 (pp)"), ("glucodensity", "glucodensity, L2")]


def fig5(seed: int = 0, path=None):
    """
    (a) Participants with CGM per week since randomization, by arm: the
        control arm is absent from the randomized phase in this extract, so
        the comparison window is weeks 26-52 (shaded).
    (b) Missing share per participant in that window, by arm -- what the
        arm-specific masking resamples.
    (c) The glucodensity contrast Delta_Q(p) = mean quantile function, RT-CGM
        minus control, on the reference data and after masking + each method.
    (d) |Delta_hat - Delta| for every method (rows) and endpoint (columns),
        shaded within each endpoint from smallest (light) to largest (dark);
        an outlined cell is one whose signed error Delta_hat - Delta has a 95%
        interval (participants resampled within arm) that excludes 0.
    The paper's eight imputers run on 7-day blocks, as in the validation
    protocol; interpolation and personalized reconstruction are also shown
    fitted over the whole 26-week window. (c) and (d) score every method on
    the common support -- the masked cells all methods fill -- so they differ
    only in what they put there.
    """
    setup()
    weekly = pd.read_csv(OUT / "r7_weekly_participants.csv", index_col=0)
    pools = np.load(OUT / "r7_arm_pools.npz")
    q = np.load(OUT / f"r7_quantiles_seed{seed}.npz", allow_pickle=True)
    con = pd.read_csv(OUT / "r7_contrasts.csv")
    con = con[(con["seed"] == seed) & (con["support"] == "common support")]

    fig = plt.figure(figsize=(12.5, 8.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 0.75, 1.75], height_ratios=[1, 1.25],
                          hspace=0.42, wspace=0.95)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1:3])

    arm_style = {"RT-CGM": dict(color=INK, ls="-"), "Control": dict(color=MUTED, ls="--")}
    w = weekly.loc[(weekly.index >= -2) & (weekly.index <= 60)]
    ax_a.axvspan(26, 52, color=GRID, alpha=0.6, lw=0)
    ax_a.text(39, 0.97, "comparison window\n(both arms on RT-CGM)", ha="center", va="top",
              transform=ax_a.get_xaxis_transform(), fontsize=8, color=INK2)
    ax_a.text(13, 0.5, "randomized phase:\nno control CGM in extract", ha="center", va="center",
              transform=ax_a.get_xaxis_transform(), fontsize=8, color=INK2)
    for arm in ("RT-CGM", "Control"):
        ax_a.step(w.index, w.get(arm, 0), where="post", lw=1.6, label=arm, **arm_style[arm])
    for wk in (13, 26):
        ax_a.axvline(wk, color=AXIS, lw=0.8, ls=":")
        ax_a.text(wk, -0.13, f"wk {wk}", transform=ax_a.get_xaxis_transform(), ha="center",
                  fontsize=7.5, color=MUTED)
    ax_a.set_xlabel("weeks since randomization", labelpad=12)
    ax_a.set_ylabel("participants with CGM data")
    ax_a.set_title("which weeks each arm contributes", fontsize=9.5, color=INK2)
    ax_a.legend(loc="lower left", fontsize=8)
    _clean(ax_a)
    _panel_letter(ax_a, "a")

    rng = np.random.default_rng(0)
    for k, arm in enumerate(("RT-CGM", "Control")):
        sh = 100 * pools[f"{arm}__shares"]
        ax_b.boxplot([sh], positions=[k], widths=0.5, showfliers=False,
                     medianprops=dict(color=INK, lw=1.5), boxprops=dict(color=INK2),
                     whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        ax_b.scatter(k + rng.normal(0, 0.07, sh.size), sh, s=6, alpha=0.35,
                     color=arm_style[arm]["color"], lw=0)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["RT-CGM", "Control"])
    ax_b.set_ylabel("% of span missing, per participant")
    ax_b.set_title("missingness by arm, wk 26-52", fontsize=9.5, color=INK2)
    _clean(ax_b)
    _panel_letter(ax_b, "b")

    arm = q["arm"]
    p = (np.arange(100) + 0.5) / 100

    def dq(Q):
        ok = np.isfinite(Q).all(axis=1)
        return (Q[ok & (arm == "RT-CGM")].mean(0) - Q[ok & (arm == "Control")].mean(0))

    for color, members in VARIANTS.values():
        for m in members:
            ax_c.plot(p, dq(q[f"{m}__common"]), color=color, **FAINT)
    ax_c.plot(p, dq(q["reference"]), color=INK, lw=2.2, label="reference (observed data)")
    for m in R7_LINES:
        st = STYLE[m]
        ax_c.plot(p, dq(q[f"{m}__common"]), color=st["color"], ls=st["ls"], lw=1.3,
                  label=st["label"])
    ax_c.axhline(0, color=AXIS, lw=0.8)
    ax_c.set_xlabel("quantile level p")
    ax_c.set_ylabel("$\\Delta_Q(p)$, RT-CGM - control (mg/dL)")
    ax_c.set_title("glucodensity contrast", fontsize=9.5, color=INK2)
    _clean(ax_c)
    _panel_letter(ax_c, "c")

    E = np.full((len(R7_ROWS), len(R7_ENDPOINTS)), np.nan)
    sig = np.zeros_like(E, dtype=bool)
    for r_, m in enumerate(R7_ROWS):
        sub = con[con["method"] == m].set_index("endpoint")
        for c_, (k, _) in enumerate(R7_ENDPOINTS):
            E[r_, c_] = sub.loc[k, "abs_error"]
            if k != "glucodensity" and "signed_error_ci_low" in sub.columns:
                lo, hi = sub.loc[k, "signed_error_ci_low"], sub.loc[k, "signed_error_ci_high"]
                sig[r_, c_] = (lo > 0) or (hi < 0)
    shade = E / np.nanmax(E, axis=0, keepdims=True)
    cmap = plt.get_cmap("Greys")
    ax_d.imshow(0.05 + 0.6 * shade, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for r_ in range(E.shape[0]):
        for c_ in range(E.shape[1]):
            ax_d.text(c_, r_, f"{E[r_, c_]:.2f}", ha="center", va="center", fontsize=7.2,
                      color="white" if shade[r_, c_] > 0.75 else INK)
            if sig[r_, c_]:
                ax_d.add_patch(plt.Rectangle((c_ - 0.46, r_ - 0.44), 0.92, 0.88, fill=False,
                                             ec=INK, lw=1.4))
    for y_ in (0.5, 8.5):
        ax_d.axhline(y_, color="white", lw=3)
    ax_d.set_xticks(range(len(R7_ENDPOINTS)))
    ax_d.set_xticklabels([lab.replace(" (", "\n(") for _, lab in R7_ENDPOINTS], fontsize=7.2)
    ax_d.xaxis.tick_top()
    ax_d.set_yticks(range(len(R7_ROWS)))
    ax_d.set_yticklabels([R7_ROW_LABELS[m] for m in R7_ROWS], fontsize=7.8)
    ax_d.tick_params(length=0)
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    ax_d.set_title("|$\\hat\\Delta - \\Delta$| by method and endpoint (common support; "
                   "7-day windows unless marked 26 wk)", fontsize=9.5, color=INK2, pad=30)
    _panel_letter(ax_d, "d", y=1.12)
    handles = [Line2D([], [], color=INK, lw=2.2, label="reference (observed data)")] + [
        Line2D([], [], color=STYLE[m]["color"], ls=STYLE[m]["ls"], label=STYLE[m]["label"])
        for m in R7_LINES] + _variant_handles() + [
        Patch(facecolor="white", edgecolor=INK, lw=1.4,
              label="(d) signed-error 95% interval excludes 0")]
    fig.legend(handles=handles, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.06),
               fontsize=8)
    if path is not None:
        fig.savefig(path)
    return fig


# ---------------------------------------------------------------------------
# Gap-band RMSE with participant-bootstrap intervals (fig:rmse_gap, revised)
# ---------------------------------------------------------------------------

# Hue = family (interpolation / MICE step / residual pipeline), style = routing,
# so the eight methods stay within the three-hue limit and read as families.
BAND_STYLE = {
    "linear_interp":         dict(color=ORANGE, ls="--", marker="s", label="linear interpolation"),
    "pooled":                dict(color=AQUA, ls="-", marker="^", label="pooled MICE"),
    "hard_cluster":          dict(color=AQUA, ls=(0, (5, 2)), marker="v", label="MICE, hard routing"),
    "soft_moe":              dict(color=AQUA, ls=":", marker="<", label="MICE, soft routing"),
    "covariate_mice":        dict(color=AQUA, ls="-.", marker=">", label="MICE + covariate columns"),
    "residual_only":         dict(color=BLUE, ls="-", marker="o", label="personalized reconstruction"),
    "residual_hard_cluster": dict(color=BLUE, ls=(0, (5, 2)), marker="D",
                                  label="personalized, hard routing"),
    "residual_soft_moe":     dict(color=BLUE, ls=":", marker="d", label="personalized, soft routing"),
}


def _two_line(bands):
    """'10-15 min' -> '10-15\\nmin', so seven band labels fit under a narrow axis."""
    return [b.replace(" min", "\nmin").replace(" h", "\nh") for b in bands]


def fig_gap_bands(boot: dict, path=None):
    """
    Per cohort: (left) pooled RMSE per gap band with 95% participant-bootstrap
    intervals; (right) the paired difference from linear interpolation, which
    is where the intervals separate -- absolute RMSE intervals overlap because
    they carry the between-participant spread both methods share.
    """
    setup()
    cohorts = list(boot)
    fig, axes = plt.subplots(len(cohorts), 2, figsize=(11.5, 3.6 * len(cohorts)),
                             gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.25,
                                          "hspace": 0.55})
    axes = np.atleast_2d(axes)
    for r, name in enumerate(cohorts):
        rm, df_ = boot[name]["rmse"], boot[name]["diff"]
        bands = [b for b in rm["band"].unique() if b != "overall"]
        x = np.arange(len(bands))
        ax = axes[r, 0]
        methods = list(BAND_STYLE)
        for k, m in enumerate(methods):
            st = BAND_STYLE[m]
            sub = rm[rm["method"] == m].set_index("band").reindex(bands)
            dx = (k - 3.5) * 0.045
            ax.errorbar(x + dx, sub["estimate"], yerr=[sub["estimate"] - sub["ci_low"],
                                                       sub["ci_high"] - sub["estimate"]],
                        color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.8, lw=1.2,
                        elinewidth=0.8, capsize=0, label=st["label"])
        ax.set_xticks(x)
        ax.set_xticklabels(_two_line(bands), fontsize=7.5)
        ax.set_ylabel("RMSE (mg/dL)")
        ax.set_title(f"{name}: RMSE by length of the masked run", fontsize=9.5, color=INK2)
        _clean(ax)
        _panel_letter(ax, "ab"[0] if r == 0 else "cd"[0])

        ax = axes[r, 1]
        for k, m in enumerate(["pooled", "residual_only"]):
            st = BAND_STYLE[m]
            sub = df_[(df_["method"] == m) & (df_["minus"] == "linear_interp")] \
                .set_index("band").reindex(bands)
            dx = (k - 0.5) * 0.12
            ax.errorbar(x + dx, sub["estimate"], yerr=[sub["estimate"] - sub["ci_low"],
                                                       sub["ci_high"] - sub["estimate"]],
                        color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.3,
                        elinewidth=1.0, capsize=0, label=f"{st['label']} - interpolation")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(_two_line(bands), fontsize=7.5)
        ax.set_ylabel("paired RMSE difference (mg/dL)")
        ax.set_title("difference from linear interpolation (below 0 = better)", fontsize=9.5,
                     color=INK2)
        ax.legend(fontsize=7.5, loc="lower left")
        _clean(ax)
        _panel_letter(ax, "b" if r == 0 else "d")
        if r == len(cohorts) - 1:
            axes[r, 0].set_xlabel("length of the masked run")
            axes[r, 1].set_xlabel("length of the masked run")
    axes[0, 0].legend(fontsize=7.2, ncols=2, loc="upper left")
    if path is not None:
        fig.savefig(path)
    return fig


if __name__ == "__main__":
    import sys
    FIG.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["fig1"]
    if "fig1" in which:
        _, st = fig1(FIG / "fig1_missingness.png")
        print({k: {kk: v for kk, v in d.items() if kk != "table"} for k, d in st.items()})
    if "fig4" in which:
        summ = {name: pd.read_csv(OUT / f"r6_{ds}_day_summary.csv")
                for ds, name in (("dataset_1", "Dataset 1"), ("dataset_2", "Dataset 2"))
                if (OUT / f"r6_{ds}_day_summary.csv").exists()}
        _, info = fig4(summ, OUT / "r6_dataset_1_day_examples.npz", FIG / "fig4_glucodensity.png")
        print(info)
