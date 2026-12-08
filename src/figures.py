"""Figures 1-5 and the supplementary version of Fig. 3."""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.data import DATASET_LOADERS, _quiet  # noqa: E402
from src.features import gap_length_distribution  # noqa: E402
from src.metrics import DEFAULT_B, cluster_weights, weighted_rmse_ci  # noqa: E402
from src.paths import FIGURES, RESULTS, TABLES  # noqa: E402
from src.robustness import BAND_LABELS, bootstrap_tables, load_sums, seed_tables  # noqa: E402

COHORTS = {"dataset_1": "Dataset 1", "dataset_2": "Dataset 2"}


INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


STYLE = {
    "reference":        dict(color=INK, ls="-", marker=None, label="reference (true)"),
    "observed_only":    dict(color=MUTED, ls=(0, (1, 1.5)), marker="x", label="Unfilled"),
    "linear_interp":    dict(color=ORANGE, ls="--", marker="s", label="Interpolation"),
    "residual_only":    dict(color=BLUE, ls="-", marker="o", label="PR"),
    "linear_interp_26w": dict(color=ORANGE, ls=(0, (6, 1.5, 1, 1.5)), marker="P",
                              label="Interpolation, 26-week window"),
    "residual_only_26w": dict(color=BLUE, ls=(0, (6, 1.5, 1, 1.5)), marker="D",
                              label="PR, 26-week window"),
    "pooled":           dict(color=AQUA, ls="-.", marker="^", label="PR+CE"),
    "ou_bridge":        dict(color=BLUE, ls=":", marker="o", mfc="none",
                             label="Sampled PR"),
    "ou_bridge_mi":     dict(color=BLUE, ls=":", marker="P", mfc="none",
                             label="Sampled PR (20-draw mean)"),
}


VARIANTS = {
    "PR+CE variants (PR+CE-h, -s, -x)":
        (AQUA, ["hard_cluster", "soft_moe", "covariate_mice"]),
    "PR variants (PR-h, -s)":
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


def _episodes(df_raw):
    summ = gap_length_distribution(df_raw)
    return summ, summ.attrs["lengths"] * summ.attrs["minutes_per_step"]


def _example_days(df_raw, min_gap=24, max_gap=120):
    """A participant with a complete day and a day with a real 2-10 h dropout."""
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


def _residual_acf():
    """Residual autocorrelation of both cohorts (src.descriptives.model_constants)."""
    return {name: json.loads((RESULTS / f"residual_acf_{ds}.json").read_text())
            for ds, name in COHORTS.items()}


def fig1(path=None):
    """Fig. 1: sensor dropout in both cohorts."""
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

    fig = plt.figure(figsize=(13.5, 6.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], width_ratios=[1, 0.9, 1.1, 1.1],
                          hspace=0.6, wspace=0.5)
    ax_a1 = fig.add_subplot(gs[0, 0:2])
    ax_a2 = fig.add_subplot(gs[1, 0:2], sharex=ax_a1, sharey=ax_a1)
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[0, 3])
    ax_d = fig.add_subplot(gs[1, 2:4])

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
    ax_b.set_xticklabels(["5 min", "1 h", "6 h", "1 d", "1 wk"], fontsize=7, rotation=45)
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

    # (d) autocorrelation of the PR residual, both cohorts, with exp(-lag/L).
    acf = _residual_acf()
    lag_h = np.arange(len(next(iter(acf.values()))["acf_median"])) / 12
    for name, a_ in acf.items():
        st = styles[name]
        L = a_["L_slots_median_participant"]
        ax_d.fill_between(lag_h, a_["acf_q25"], a_["acf_q75"], color=st["color"], alpha=0.10, lw=0)
        ax_d.plot(lag_h, a_["acf_median"], color=st["color"], ls=st["ls"], lw=1.8,
                  label=f"{name}: median participant (band: IQR)")
        ax_d.plot(lag_h, np.exp(-np.arange(len(lag_h)) / L), color=ORANGE,
                  ls=st["ls"], lw=1.4,
                  label=f"{name}: exp(-lag/L), L = {L / 12:.2f} h ({L:.0f} slots)")
        ax_d.axvline(L / 12, color=st["color"], lw=0.8, ls=":")
        ax_d.plot([L / 12], [np.exp(-1)], marker="o", ms=4.5, color=ORANGE, zorder=5)
    ax_d.axhline(0, color=AXIS, lw=0.8)
    ax_d.set_xlim(0, 12)
    ax_d.set_xticks(range(0, 13, 2))
    ax_d.set_xlabel("lag (h)")
    ax_d.set_ylabel("autocorrelation of PR residual")
    ax_d.set_title("residual after removing level and diurnal profile", fontsize=9.5, color=INK2)
    ax_d.legend(fontsize=7.2, loc="upper right")
    _clean(ax_d, grid_axis="both")
    _panel_letter(ax_d, "d")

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
        (RESULTS / "fig1_stats.json").write_text(json.dumps(stats, indent=1))
    return fig, stats


def pick_example(npz, cond="8h", min_range=100.0):
    """The example day: median PR gap RMSE among days with a gap range above min_range."""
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


DAY_CONDS = ["1 h", "2 h", "4 h", "8 h", "16 h", "empirical"]


WEEK_CONDS = ["24 h", "48 h", "72 h"]


# Methods drawn in Fig. 4.
DENSITY_METHODS = ["observed_only", "linear_interp", "residual_only", "ou_bridge"]


def fig4(summaries: dict, example_npz: str, path=None, example_cond="8h", week_summaries=None):
    """Fig. 4: preservation of the glucodensity and CGM metrics."""
    setup()
    z = np.load(example_npz, allow_pickle=True)
    i = pick_example(z, example_cond)
    ref, gap = z[f"{example_cond}__W"][i], z[f"{example_cond}__gap"][i]
    preds = {m: z[f"{example_cond}__{m}"][i] for m in ("linear_interp", "residual_only")}
    preds["ou_bridge"] = z[f"{example_cond}__ou_draw0"][i]

    cohorts = list(summaries)
    fig = plt.figure(figsize=(13, 3.0 + 2.6 * len(cohorts)))
    gs = fig.add_gridspec(1 + len(cohorts), 4, height_ratios=[1.25] + [1] * len(cohorts),
                          hspace=0.62, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_b = fig.add_subplot(gs[0, 3])

    hours = np.arange(288) / 12
    gi = np.flatnonzero(gap)
    ax_a.axvspan(hours[gi[0]], hours[gi[-1]] + 1 / 12, color=GRID, alpha=0.6, lw=0)
    ax_a.text((hours[gi[0]] + hours[gi[-1]]) / 2, 0.98, "inserted gap (8 h)",
              transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=8,
              color=INK2)
    ax_a.plot(hours, np.where(gap, np.nan, ref), color=INK, lw=1.5, label="observed (Unfilled)")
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
    ax_a.legend(ncols=5, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2))
    _clean(ax_a, grid_axis=None)
    _panel_letter(ax_a, "a")
    ax_a.text(1, 1.03, f"Dataset 1, participant {z[f'{example_cond}__PtID'][i]}",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)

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

    # x positions: within-day block 0..5 (5 = empirical), gap, multi-day block.
    x_day = {c: k for k, c in enumerate(DAY_CONDS)}
    x_day["empirical"] = len(DAY_CONDS) - 1 + 0.35
    off = max(x_day.values()) + 1.6
    x_week = {c: off + k for k, c in enumerate(WEEK_CONDS)}
    xticks = list(x_day.values()) + list(x_week.values())
    xlabels = [c.replace(" ", "") if c != "empirical" else "emp." for c in x_day] + \
        [c.replace(" ", "") for c in x_week]
    sep = (max(x_day.values()) + off) / 2
    panels = [("w2", "W$_2$ to reference (mg/dL)"), ("abs_tir", "|error| TIR (pp)"),
              ("abs_cv", "|error| CV (pp)"), ("abs_tbr70", "|error| TBR<70 (pp)")]
    for r, cohort in enumerate(cohorts):
        blocks = [(summaries[cohort].set_index(["condition", "method"]), x_day, DAY_CONDS)]
        if week_summaries and cohort in week_summaries:
            blocks.append((week_summaries[cohort].set_index(["condition", "method"]),
                           x_week, WEEK_CONDS))
        for c, (metric, ylabel) in enumerate(panels):
            ax = fig.add_subplot(gs[1 + r, c])
            for k, m in enumerate(DENSITY_METHODS):
                st = STYLE[m]
                dx = (k - 1.5) * 0.07
                for s, xmap, conds in blocks:
                    mm = "ou_bridge_mi" if (m == "ou_bridge" and metric == "w2") else m
                    y = np.array([s.loc[(cd, mm), metric] for cd in conds])
                    lo = np.array([s.loc[(cd, mm), f"{metric}_lo"] for cd in conds])
                    hi = np.array([s.loc[(cd, mm), f"{metric}_hi"] for cd in conds])
                    xs = np.array([xmap[cd] for cd in conds]) + dx
                    line = np.array([cd != "empirical" for cd in conds])
                    ax.plot(xs[line], y[line], color=st["color"], ls=st["ls"], lw=1.3,
                            marker=st["marker"], ms=4.2, mfc=st.get("mfc", st["color"]))
                    ax.errorbar(xs, y, yerr=[y - lo, hi - y], fmt="none", ecolor=st["color"],
                                elinewidth=0.9, capsize=0)
                    ax.plot(xs[~line], y[~line], ls="none", marker=st["marker"], ms=4.2,
                            color=st["color"], mfc=st.get("mfc", st["color"]))
                    if metric == "w2" and m == "ou_bridge":      # expected W2 of one draw
                        y1 = np.array([s.loc[(cd, "ou_bridge"), "w2"] for cd in conds])
                        ax.plot(xs[line] + 0.06, y1[line], color=BLUE, ls=(0, (1, 2)), lw=1.0,
                                alpha=0.6)
            ax.set_xticks(xticks)
            ax.set_xticklabels(xlabels, fontsize=7.2)
            if len(blocks) > 1:
                ax.axvline(sep, color=AXIS, lw=0.8)
            else:
                ax.axvline(len(DAY_CONDS) - 1 - 0.15, color=AXIS, lw=0.6)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_ylim(bottom=0)
            _clean(ax)
            if r == 0:
                ax.text(np.mean(list(x_day.values())), 1.02, "within-day",
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=6.8, color=INK2)
                if len(blocks) > 1:
                    ax.text(np.mean(list(x_week.values())), 1.02, "multi-day",
                            transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=6.8, color=INK2)
            if c == 0:
                _panel_letter(ax, "c" if r == 0 else "", y=1.12)
                ax.text(-0.42, 0.5, cohort, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=9.5, color=INK, fontweight="bold")
            if c == 1 and r == 0:
                _panel_letter(ax, "d", y=1.12)
            if r == len(cohorts) - 1:
                ax.set_xlabel("gap duration", fontsize=8)
    handles = [Line2D([], [], color=STYLE[m]["color"], ls=STYLE[m]["ls"],
                      marker=STYLE[m]["marker"], mfc=STYLE[m].get("mfc", STYLE[m]["color"]),
                      label=STYLE[m]["label"] if m != "ou_bridge"
                      else "Sampled PR (c: 20-draw mean; d: one draw)") for m in DENSITY_METHODS] + [
        Line2D([], [], color=BLUE, ls=(0, (1, 2)), lw=1.0, alpha=0.6,
               label="Sampled PR, single draw (c only)")]
    fig.legend(handles=handles, ncols=5, loc="lower center", bbox_to_anchor=(0.5, -0.03),
               fontsize=8)
    if path is not None:
        fig.savefig(path)
    return fig, {"example_PtID": int(z[f"{example_cond}__PtID"][i]),
                 "example_day": int(z[f"{example_cond}__day"][i])}


# Main lines of panel (c); the remaining 7-day imputers are drawn as variants.
TRIAL_LINES = ["observed_only", "linear_interp", "pooled", "residual_only",
            "linear_interp_26w", "residual_only_26w"]


TRIAL_ROWS = ["observed_only", "linear_interp", "pooled", "hard_cluster", "soft_moe",
           "covariate_mice", "residual_only", "residual_hard_cluster", "residual_soft_moe",
           "linear_interp_26w", "residual_only_26w"]


TRIAL_ROW_LABELS = {
    "observed_only": "Unfilled", "linear_interp": "Interpolation",
    "pooled": "PR+CE", "hard_cluster": "PR+CE-h",
    "soft_moe": "PR+CE-s", "covariate_mice": "PR+CE-x",
    "residual_only": "PR",
    "residual_hard_cluster": "PR-h",
    "residual_soft_moe": "PR-s",
    "linear_interp_26w": "Interpolation, 26 wk",
    "residual_only_26w": "PR, 26 wk",
}


TRIAL_ENDPOINTS = [("mean", "mean (mg/dL)"), ("cv", "CV (%)"), ("tir", "TIR (pp)"),
                ("tbr70", "TBR<70 (pp)"), ("tbr54", "TBR<54 (pp)"), ("tar180", "TAR>180 (pp)"),
                ("tar250", "TAR>250 (pp)"), ("glucodensity", "glucodensity, L2")]


def fig5(seed: int = 0, path=None):
    """Fig. 5: between-arm contrasts in Dataset 2, weeks 26-52."""
    setup()
    weekly = pd.read_csv(RESULTS / "trial_weekly_participants.csv", index_col=0)
    pools = np.load(RESULTS / "trial_arm_pools.npz")
    q = np.load(RESULTS / f"trial_quantiles_seed{seed}.npz", allow_pickle=True)
    con = pd.read_csv(RESULTS / "trial_contrasts.csv")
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
    for m in TRIAL_LINES:
        st = STYLE[m]
        ax_c.plot(p, dq(q[f"{m}__common"]), color=st["color"], ls=st["ls"], lw=1.3,
                  label=st["label"])
    ax_c.axhline(0, color=AXIS, lw=0.8)
    ax_c.set_xlabel("quantile level p")
    ax_c.set_ylabel("$\\Delta_Q(p)$, RT-CGM - control (mg/dL)")
    ax_c.set_title("glucodensity contrast", fontsize=9.5, color=INK2)
    _clean(ax_c)
    _panel_letter(ax_c, "c")

    E = np.full((len(TRIAL_ROWS), len(TRIAL_ENDPOINTS)), np.nan)
    sig = np.zeros_like(E, dtype=bool)
    for r_, m in enumerate(TRIAL_ROWS):
        sub = con[con["method"] == m].set_index("endpoint")
        for c_, (k, _) in enumerate(TRIAL_ENDPOINTS):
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
    ax_d.set_xticks(range(len(TRIAL_ENDPOINTS)))
    ax_d.set_xticklabels([lab.replace(" (", "\n(") for _, lab in TRIAL_ENDPOINTS], fontsize=7.2)
    ax_d.xaxis.tick_top()
    ax_d.set_yticks(range(len(TRIAL_ROWS)))
    ax_d.set_yticklabels([TRIAL_ROW_LABELS[m] for m in TRIAL_ROWS], fontsize=7.8)
    ax_d.tick_params(length=0)
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    ax_d.set_title("|$\\hat\\Delta - \\Delta$| by method and endpoint (common support; "
                   "7-day windows unless marked 26 wk)", fontsize=9.5, color=INK2, pad=30)
    _panel_letter(ax_d, "d", y=1.12)
    handles = [Line2D([], [], color=INK, lw=2.2, label="reference (observed data)")] + [
        Line2D([], [], color=STYLE[m]["color"], ls=STYLE[m]["ls"], label=STYLE[m]["label"])
        for m in TRIAL_LINES] + _variant_handles() + [
        Patch(facecolor="white", edgecolor=INK, lw=1.4,
              label="(d) signed-error 95% interval excludes 0")]
    fig.legend(handles=handles, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.06),
               fontsize=8)
    if path is not None:
        fig.savefig(path)
    return fig


BAND_STYLE = {
    "linear_interp":         dict(color=ORANGE, ls="--", marker="s", label="Interpolation"),
    "pooled":                dict(color=AQUA, ls="-", marker="^", label="PR+CE"),
    "hard_cluster":          dict(color=AQUA, ls=(0, (5, 2)), marker="v", label="PR+CE-h"),
    "soft_moe":              dict(color=AQUA, ls=":", marker="<", label="PR+CE-s"),
    "covariate_mice":        dict(color=AQUA, ls="-.", marker=">", label="PR+CE-x"),
    "residual_only":         dict(color=BLUE, ls="-", marker="o", label="PR"),
    "residual_hard_cluster": dict(color=BLUE, ls=(0, (5, 2)), marker="D",
                                  label="PR-h"),
    "residual_soft_moe":     dict(color=BLUE, ls=":", marker="d", label="PR-s"),
}


def _two_line(bands):
    """Two-line band labels."""
    return [b.replace(" min", "\nmin").replace(" h", "\nh") for b in bands]


def fig_gap_bands(boot: dict, path=None):
    """RMSE and difference from interpolation by masked-run length, all variants."""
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
                        elinewidth=1.0, capsize=0, label=f"{st['label']} - Interpolation")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(_two_line(bands), fontsize=7.5)
        ax.set_ylabel("paired RMSE difference (mg/dL)")
        ax.set_title("difference from Interpolation (below 0 = better)", fontsize=9.5,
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


def band_rmse_seed0(dataset: str) -> pd.DataFrame:
    """RMSE of Interpolation and PR per band, seed 0."""
    s = load_sums(dataset, "gap", 0, with_twi=False)
    pts = np.sort(s["PtID"].unique())
    W = cluster_weights(len(pts), B=DEFAULT_B, seed=0)
    rows = []
    for band in list(BAND_LABELS):
        sub = s[s["band"] == band]
        sse = sub.pivot_table(index="PtID", columns="method", values="sse", aggfunc="sum") \
            .reindex(pts).fillna(0.0)
        n = sub.pivot_table(index="PtID", columns="method", values="n", aggfunc="sum") \
            .reindex(pts).fillna(0.0)
        for m in ("linear_interp", "residual_only"):
            r = weighted_rmse_ci(sse[m].to_numpy(), n[m].to_numpy(), W)
            rows.append({"dataset": dataset, "band": band, "method": m, **r,
                         "cells": int(n[m].sum())})
    return pd.DataFrame(rows)


def paired_diff_seedavg(dataset: str, seeds=range(10), scheme="gap") -> pd.DataFrame:
    """Interpolation minus PR per band, averaged over seeds."""
    sums = {sd: load_sums(dataset, scheme, sd, with_twi=False) for sd in seeds}
    pts = np.sort(np.unique(np.concatenate([s["PtID"].unique() for s in sums.values()])))
    W = cluster_weights(len(pts), B=DEFAULT_B, seed=0)
    rows = []
    for band in list(BAND_LABELS) + ["overall"]:
        est, boot, per_seed = [], [], {}
        for sd, s in sums.items():
            sub = s[s["band"] == band]
            if sub.empty:
                continue
            g = {}
            for k in ("sse", "n"):
                g[k] = sub.pivot_table(index="PtID", columns="method", values=k, aggfunc="sum") \
                    .reindex(pts).fillna(0.0)
            n = np.minimum(g["n"]["linear_interp"], g["n"]["residual_only"]).to_numpy()
            si, sp = g["sse"]["linear_interp"].to_numpy(), g["sse"]["residual_only"].to_numpy()
            e = np.sqrt(si.sum() / n.sum()) - np.sqrt(sp.sum() / n.sum())
            with np.errstate(invalid="ignore", divide="ignore"):
                b = np.sqrt((W @ si) / (W @ n)) - np.sqrt((W @ sp) / (W @ n))
            est.append(e)
            boot.append(b)
            per_seed[sd] = e
        boot = np.vstack(boot)
        bm = np.nanmean(boot, axis=0)
        rows.append({"dataset": dataset, "band": band, "estimate": float(np.mean(est)),
                     "ci_low": float(np.nanquantile(bm, 0.025)),
                     "ci_high": float(np.nanquantile(bm, 0.975)),
                     "n_seeds": len(est), "sd_over_seeds": float(np.std(est, ddof=1)),
                     "seeds_pr_better": int(np.sum(np.array(est) > 0))})
    return pd.DataFrame(rows)


def fig3(path=None):

    setup()
    rm = {ds: band_rmse_seed0(ds) for ds in COHORTS}
    pdiff = {ds: paired_diff_seedavg(ds) for ds in COHORTS}
    bands = list(BAND_LABELS)
    x = np.arange(len(bands))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), gridspec_kw={"wspace": 0.32})
    for ax, (ds, name), letter in zip(axes[:2], COHORTS.items(), "ab"):
        for k, m in enumerate(("linear_interp", "residual_only")):
            st = STYLE[m]
            sub = rm[ds][rm[ds]["method"] == m].set_index("band").reindex(bands)
            dx = (k - 0.5) * 0.12
            ax.errorbar(x + dx, sub["estimate"], yerr=[sub["estimate"] - sub["ci_low"],
                                                       sub["ci_high"] - sub["estimate"]],
                        color=st["color"], ls=st["ls"], marker=st["marker"], ms=4.5, lw=1.4,
                        elinewidth=1.0, capsize=0, label=st["label"])
        ax.set_xticks(x)
        ax.set_xticklabels(_two_line(bands), fontsize=7.5)
        ax.set_xlabel("length of the masked run")
        ax.set_ylabel("RMSE (mg/dL)")
        ax.set_title(f"{name}: RMSE, gap-realistic masking (seed 0)", fontsize=9.5, color=INK2)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc="upper left")
        _clean(ax)
        _panel_letter(ax, letter)
    ax = axes[2]
    sty = {"dataset_1": dict(color=INK, ls="-", marker="o"),
           "dataset_2": dict(color=INK2, ls="--", marker="^")}
    for k, (ds, name) in enumerate(COHORTS.items()):
        d = pdiff[ds].set_index("band").reindex(bands)
        dx = (k - 0.5) * 0.12
        ax.errorbar(x + dx, d["estimate"], yerr=[d["estimate"] - d["ci_low"],
                                                 d["ci_high"] - d["estimate"]],
                    ms=4.5, lw=1.4, elinewidth=1.0, capsize=0, label=name, **sty[ds])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(_two_line(bands), fontsize=7.5)
    ax.set_xlabel("length of the masked run")
    ax.set_ylabel("Interpolation $-$ PR, RMSE (mg/dL)")
    ax.set_title("Interpolation minus PR, mean of seeds 0-9", fontsize=9.5,
                 color=INK2)
    ax.legend(fontsize=8, loc="upper left")
    _clean(ax)
    _panel_letter(ax, "c")
    if path is not None:
        fig.savefig(path)
    return fig, rm, pdiff


def fig_supp_variants(path=None):
    """Supplementary figure: Fig. 3 with all variants."""
    boot = {name: bootstrap_tables(ds, "gap") for ds, name in COHORTS.items()}
    fig = fig_gap_bands(boot, path=path)
    return fig, boot


def fig2(path=None, seeds=range(10)):
    """Fig. 2: RMSE under Bernoulli and gap-realistic masking."""
    setup()
    main = ["linear_interp", "residual_only"]
    variants = ["pooled", "hard_cluster", "soft_moe", "covariate_mice",
                "residual_hard_cluster", "residual_soft_moe"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"wspace": 0.28})
    for ax, scheme, title, letter in zip(axes, ("bernoulli", "gap"),
                                         ("Bernoulli masking", "gap-realistic masking"), "ab"):
        for j, (ds, name) in enumerate(COHORTS.items()):
            boot = bootstrap_tables(ds, scheme)["rmse"]
            boot = boot[boot["band"] == "overall"].set_index("method")
            per_seed = seed_tables(ds, scheme, seeds)["per_seed"].xs("overall", level="band")
            for k, m in enumerate(main):
                st = STYLE[m]
                x = j + (k - 0.5) * 0.36
                ax.scatter(np.full(per_seed.shape[1], x - 0.09), per_seed.loc[m], s=9,
                           color=st["color"], alpha=0.7, lw=0)
                r = boot.loc[m]
                ax.errorbar(x, r["estimate"], yerr=[[r["estimate"] - r["ci_low"]],
                                                    [r["ci_high"] - r["estimate"]]],
                            color=st["color"], marker=st["marker"], ms=7, ls="none",
                            elinewidth=1.4, label=st["label"] if j == 0 else None)
            for k, m in enumerate(variants):
                ax.plot(j + 0.18 + 0.05 + 0.035 * k, boot.loc[m, "estimate"], marker="o",
                        ms=3.5, ls="none", color=BAND_STYLE[m]["color"], alpha=0.45,
                        label="PR variants" if (j == 0 and k == 0) else None)
        ax.set_xticks(range(len(COHORTS)))
        ax.set_xticklabels(COHORTS.values())
        ax.set_xlim(-0.5, len(COHORTS) - 0.4)
        ax.set_ylabel("pooled RMSE (mg/dL)")
        ax.set_title(title, fontsize=9.5, color=INK2)
        ax.legend(fontsize=7.5, loc="best")
        _clean(ax)
        _panel_letter(ax, letter)
    if path is not None:
        fig.savefig(path)
    return fig


def all_figures() -> None:
    """Every figure; needs the results of both datasets."""
    day = {n: pd.read_csv(RESULTS / f"biomarkers_{ds}_day_summary.csv") for ds, n in COHORTS.items()}
    week = {n: pd.read_csv(RESULTS / f"biomarkers_{ds}_week_summary.csv") for ds, n in COHORTS.items()}
    fig1(FIGURES / "fig1_missingness.pdf")
    fig2(FIGURES / "fig2_masking_reversal.pdf")
    _, rmse, paired = fig3(FIGURES / "fig3_gap_length.pdf")
    pd.concat(rmse.values()).to_csv(TABLES / "fig3_rmse_by_band_seed0.csv", index=False)
    pd.concat(paired.values()).to_csv(TABLES / "fig3_paired_diff_seedavg.csv", index=False)
    fig4(day, RESULTS / "biomarkers_dataset_1_day_examples.npz", FIGURES / "fig4_glucodensity.pdf",
         week_summaries=week)
    fig5(seed=0, path=FIGURES / "fig5_trial_contrast.pdf")
    fig_supp_variants(FIGURES / "figS_gap_length_variants.pdf")
    plt.close("all")
