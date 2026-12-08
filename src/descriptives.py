"""Cohort description, missingness tests, alignment, phenotypes and model constants."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.clustering import run_full_analysis
from src.covariates import (build_demographic_predictors, build_demographic_predictors_ds2,
                            build_hba1c_ds2, fit_multivariable, screen_predictors,
                            test_quadratic)
from src.data import DATA_PATHS, DATASET_LOADERS, _parse_lab_value, _quiet
from src.features import (analyze_missingness_dependence, compute_dia_missingness_features,
                          concatenate_days, gap_length_distribution, pool_days_by_patient,
                          segmented_dwt, segmented_energy_contributions,
                          segmented_mean_coefficient)
from src.imputers import (_sample_real_gap_lengths, extract_patient_window,
                          extract_routing_features, mask_observed_fraction)
from src.paths import RESULTS
from src.residual import (_decay_lengths, _local_blup, check_alignment, day_cube_from_long,
                          prepare_residual_space, register_profiles)

FACETS = ["pct_missing", "longest_gap_frac", "frag_frac"]
MAX_LAG = 144   # 12 h of five-minute slots


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, pd.Index)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (pd.Series, pd.DataFrame)):
        return _jsonable(o.to_dict())
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.generic):
        return o.item()
    return o


def _write_json(name: str, obj) -> None:
    (RESULTS / f"{name}.json").write_text(json.dumps(_jsonable(obj), indent=1, default=str))


def _raw_tables(dataset: str):
    """(daily CGM rows, raw patient table, wide laboratory table, coded predictors)."""
    p = DATA_PATHS[dataset]
    sep = "|" if dataset == "dataset_1" else ","
    demo = pd.read_csv(p["demo"], sep=sep)
    lab = pd.read_csv(p["lab"], sep=sep)
    cgm = pd.read_csv(p["cgm"])
    if dataset == "dataset_1":
        lab_wide = (lab.assign(Value=lab["Value"].apply(_parse_lab_value))
                    .pivot_table(index="PtID", columns="Analyte", values="Value", aggfunc="first"))
        predictors, _ = build_demographic_predictors(demo)
    else:
        lab_wide = build_hba1c_ds2(lab)
        predictors, _ = build_demographic_predictors_ds2(demo)
    return cgm, demo, lab_wide, predictors


def cohort_summary(dataset: str) -> None:
    cgm, demo, lab_wide, predictors = _raw_tables(dataset)
    cols = [c for c in cgm.columns if c.startswith("CGM_")]
    X = cgm[cols].to_numpy(float)
    v = X[np.isfinite(X)]
    days = cgm.groupby("PtID").size()
    sex_col = "Gender"
    out = {
        "patients_with_cgm": cgm["PtID"].nunique(),
        "patients_with_covariates": demo["PtID"].nunique(),
        "patient_days": len(cgm),
        "days_per_patient": {"median": days.median(), "min": days.min(), "max": days.max()},
        "readings_per_day": len(cols),
        "missing_cells_pct": 100 * (1 - v.size / X.size),
        "glucose_mean": v.mean(), "glucose_sd": v.std(ddof=1),
        "glucose_min": v.min(), "glucose_max": v.max(),
        # shares of all stored cells, missing ones included
        "pct_of_cells_at_or_below_40": 100 * (v <= 40).sum() / X.size,
        "pct_of_cells_at_or_above_400": 100 * (v >= 400).sum() / X.size,
        "sex_counts": demo[sex_col].value_counts().to_dict(),
        "raw_patient_table_columns": demo.shape[1],
        "demographic_predictors": len(predictors.attrs["main"]),
        "laboratory_predictors": list(lab_wide.columns),
    }
    if dataset == "dataset_1":
        age = demo[[c for c in demo.columns if c == "T1DDiagAge"][0]]
        out["age_at_diagnosis_median"] = age.median()
    else:
        out["age_median"] = predictors["Age"].median()
        out["age_range"] = [predictors["Age"].min(), predictors["Age"].max()]
        out["arm_counts"] = demo["TxGroup"].value_counts().to_dict()
        d = pd.to_datetime(cgm["dia"])
        span = d.groupby(cgm["PtID"]).agg(lambda s: (s.max() - s.min()).days + 1)
        out["calendar_span_median_days"] = span.median()
        out["recorded_share_of_span_median_pct"] = 100 * (days / span).median()
        out["recorded_share_of_span_pooled_pct"] = 100 * days.sum() / span.sum()
        out["patients_recording_every_day_pct"] = 100 * (days == span).mean()
    _write_json(f"cohort_{dataset}", out)

    g = gap_length_distribution(cgm)
    lengths, step = g.attrs["lengths"], g.attrs["minutes_per_step"]
    g.to_csv(RESULTS / f"gap_bands_{dataset}.csv")
    _write_json(f"dropout_{dataset}", {
        "episodes": len(lengths),
        "patient_days_missing": lengths.sum() * step / 60 / 24,
        "median_minutes": np.median(lengths) * step,
        "p90_minutes": np.percentile(lengths, 90) * step,
        "longest_hours": lengths.max() * step / 60,
        "single_reading_pct": 100 * (lengths == 1).mean(),
        "missing_time_in_episodes_ge_1h_pct":
            100 * lengths[lengths * step >= 60].sum() / lengths.sum(),
        "missing_time_in_episodes_gt_6h_pct":
            100 * lengths[lengths * step > 360].sum() / lengths.sum(),
    })


def covariate_tests(dataset: str) -> None:
    cgm, _, lab_wide, predictors = _raw_tables(dataset)
    frame = (compute_dia_missingness_features(cgm)
             .join(predictors, how="inner").join(lab_wide, how="left"))
    cols = list(predictors.attrs["main"]) + list(lab_wide.columns)

    # fixed unit dispersion against estimated dispersion, on a small model
    small = (["Gender", "T1DDiagAge", "ExerciseDaysPerWeek"] if dataset == "dataset_1"
             else ["Gender", "Age", "DiabetesDuration"]) + list(lab_wide.columns)
    fits = {s: analyze_missingness_dependence(frame, FACETS, small, target_is_indicator=True,
                                              scale=s) for s in (1.0, "X2")}
    (fits[1.0]["summary"].set_index(["target", "predictor"])[["coef", "p_value"]]
     .join(fits["X2"]["summary"].set_index(["target", "predictor"])[["p_value"]],
           lsuffix="_fixed_scale", rsuffix="_estimated_scale")
     .to_csv(RESULTS / f"missingness_scale_comparison_{dataset}.csv"))

    screen = screen_predictors(frame, FACETS, cols, alpha=0.05)
    screen.to_csv(RESULTS / f"missingness_screen_{dataset}.csv", index=False)
    quad = test_quadratic(frame, FACETS, cols, min_unique=6, alpha=0.05)
    quad.to_csv(RESULTS / f"missingness_quadratic_{dataset}.csv", index=False)

    # Stage B: every term flagged at uncorrected p < 0.05, jointly.
    linear = set(screen.loc[screen["p_value"] < 0.05, "predictor"])
    curved = set(quad.loc[quad["p_value"] < 0.05, "predictor"])
    terms = sorted((linear | curved) - {"AgeAtDiagnosis"})
    joint = fit_multivariable(frame, FACETS, terms,
                              quadratic_cols=[c for c in sorted(curved) if c in terms], alpha=0.05)
    joint["summary"].to_csv(RESULTS / f"missingness_joint_{dataset}.csv", index=False)
    joint["vif"].to_csv(RESULTS / f"missingness_joint_vif_{dataset}.csv")


def alignment(dataset: str) -> None:
    cgm = pd.read_csv(DATA_PATHS[dataset]["cgm"])
    cube, _ = day_cube_from_long(cgm)
    out = check_alignment(cube)
    reg = register_profiles(cube)
    n_slots = cube.shape[2]
    profiles = []
    for block in cube:
        with np.errstate(invalid="ignore"):
            v = np.nanmean(block, axis=0)
        profiles.append(v - np.nanmean(v) if np.isfinite(v).sum() >= 240 else None)
    keep = np.array([p is not None for p in profiles])
    P = np.nan_to_num(np.array([p for p in profiles if p is not None]))
    lags = reg["lags"][keep]
    shifted = np.array([np.roll(p, -k) for p, k in zip(P, lags)])
    distance = np.minimum(lags % n_slots, n_slots - (lags % n_slots))
    out["registered_pooled_amplitude"] = float(np.ptp(shifted.mean(0)))
    registered = reg["registered"][keep]
    out["pct_registered_more_than_4h_from_common_phase"] = float(
        100 * (distance[registered] > 48).mean())
    _write_json(f"alignment_{dataset}", out)


# Haar level and unit of the phenotype features, as used for the paper's tables.
PHENOTYPE_FEATURES = {"dataset_1": {"level": 5, "per_day": True},
                      "dataset_2": {"level": 8, "per_day": False}}


def phenotypes(dataset: str) -> None:
    """One feature vector per participant; see PHENOTYPE_FEATURES."""
    cfg = PHENOTYPE_FEATURES[dataset]
    cgm = pd.read_csv(DATA_PATHS[dataset]["cgm"])
    dwt = segmented_dwt(concatenate_days(cgm), wavelet="haar", level=cfg["level"], max_gap=10,
                        df_dia_dia=cgm, per_day=cfg["per_day"])
    if cfg["per_day"]:
        dwt = pool_days_by_patient(dwt)
    spaces = {"rc": segmented_energy_contributions(dwt),
              "rc_log": segmented_energy_contributions(dwt, log=True),
              "mc": segmented_mean_coefficient(dwt)}
    keep = np.logical_and.reduce([np.isfinite(X).all(axis=1) for X in spaces.values()])
    spaces = {k: X[keep] for k, X in spaces.items()}
    res = run_full_analysis(spaces, k_max=100, random_state=42)

    tendency, stability = [], []
    for name, rep in res["clusterability"].items():
        gap = rep["gap"]
        selected = gap.index[gap["select_k"]]
        tendency.append({
            "space": name, "n": rep["n"], "hopkins": rep["hopkins_summary"]["mean"],
            "gap_k": int(selected[0]) if len(selected) else None,
            "pc1_modes": rep["dip_pc1"]["observed_modes"], "pc1_p": rep["dip_pc1"]["p_value"],
            "pc2_modes": rep["dip_pc2"]["observed_modes"], "pc2_p": rep["dip_pc2"]["p_value"],
            "silhouette": rep["permutation"]["observed_silhouette"],
            "silhouette_k": rep["permutation"]["k"],
            "silhouette_p": rep["permutation"]["p_value"]})
    for name, rep in res["stability"].items():
        cand = rep["candidates"]
        noise = float((cand["hdbscan_labels"] == -1).mean())
        for k, s in rep["by_k"].items():
            boot = s["bootstrap"]
            stability.append({
                "space": name, "k": k, "primary_k": rep["primary_k"], "bic_k": rep["bic_k"],
                "sizes": " / ".join(map(str, boot["size"])),
                "jaccard": " / ".join(f"{j:.3f}" for j in boot["mean_jaccard"]),
                "stable_clusters": int((boot["mean_jaccard"] > 0.75).sum()),
                "pac": s["consensus"]["pac"], "split_half_ari": s["split_half"]["mean"],
                "hdbscan_noise_share": noise})
    pd.DataFrame(tendency).to_csv(RESULTS / f"phenotype_tendency_{dataset}.csv", index=False)
    pd.DataFrame(stability).to_csv(RESULTS / f"phenotype_stability_{dataset}.csv", index=False)
    res["cross_representation_ari"].to_csv(RESULTS / f"phenotype_cross_ari_{dataset}.csv")


def pooled_acf(R: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """Correlation of residual pairs at each lag, pooled over participants (rows)."""
    out = np.full(max_lag + 1, np.nan)
    for lag in range(max_lag + 1):
        a, b = (R, R) if lag == 0 else (R[:, :-lag], R[:, lag:])
        ok = np.isfinite(a) & np.isfinite(b)
        x, y = a[ok], b[ok]
        out[lag] = np.corrcoef(x, y)[0, 1] if x.size > 30 else np.nan
    return out


def participant_acf(R: np.ndarray, max_lag: int = MAX_LAG) -> np.ndarray:
    """(participants x lags) autocorrelation of each participant's residual."""
    out = np.full((R.shape[0], max_lag + 1), np.nan)
    for i, r in enumerate(R):
        for lag in range(max_lag + 1):
            a, b = (r, r) if lag == 0 else (r[:-lag], r[lag:])
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 30:
                out[i, lag] = np.corrcoef(a[ok], b[ok])[0, 1]
    return out


def model_constants(dataset: str) -> None:
    """Residual autocorrelation (unmasked windows) and the constants w, reliability and L (seed-0 gap-realistic masked windows)."""
    with _quiet():
        df, cov = DATASET_LOADERS[dataset]()
        W = extract_patient_window(df, n_days=7)
        ctx = prepare_residual_space(W, cov.reindex(W.index), None, seed=0)
        masked, _ = mask_observed_fraction(W, frac=0.2, scheme="gap", seed=0,
                                           gap_length_pool=_sample_real_gap_lengths(df))
        dyn = extract_routing_features(masked)
        main = prepare_residual_space(masked.loc[dyn.index], cov.reindex(dyn.index), dyn, seed=0)
    R = ctx["residual"].to_numpy(float)
    parts = main["components"]
    main_L = _decay_lengths(main["residual"].to_numpy(float))
    own_L = _decay_lengths(R)
    P = participant_acf(R)
    median_acf = np.nanmedian(P, axis=0)
    _write_json(f"residual_acf_{dataset}", {
        "n_participants": int(R.shape[0]),
        "acf_pooled": pooled_acf(R),
        "acf_median": median_acf,
        "acf_q25": np.nanpercentile(P, 25, axis=0),
        "acf_q75": np.nanpercentile(P, 75, axis=0),
        "L_slots_median_participant": float(np.nanmedian(own_L)),
    })
    _write_json(f"model_constants_{dataset}", {
        "level_weight_w_median": parts["w"].median(),
        "level_weight_w_mean": parts["w"].mean(),
        "profile_reliability_median": parts["profile_reliability"].median(),
        "profile_reliability_mean": parts["profile_reliability"].mean(),
        "decay_length_L_slots_median_own": float(np.nanmedian(main_L)),
        "decay_length_L_slots_median_blended": float(main["seed_parts"]["decay_length"].median()),
        "median_acf_at_30min_2h_3h": [median_acf[6], median_acf[24], median_acf[36]],
    })


def check_two_anchor_formula(n_rows: int = 40, n_cols: int = 400, seed: int = 0) -> dict:
    """Two-anchor predictor against its formula and against Gaussian conditioning on all observed cells."""
    L = np.random.default_rng(seed).uniform(10, 60, n_rows)
    rng = np.random.default_rng(seed)
    phi = np.exp(-1.0 / L)
    X = np.empty((n_rows, n_cols))
    X[:, 0] = rng.standard_normal(n_rows)
    for t in range(1, n_cols):
        X[:, t] = phi * X[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(n_rows)
    R = X.copy()
    for i in range(n_rows):
        for _ in range(4):
            length = int(rng.integers(1, 60))
            s = int(rng.integers(1, n_cols - length - 1))
            R[i, s:s + length] = np.nan
    R[0, :7] = np.nan           # left edge: one anchor only
    R[1, -9:] = np.nan          # right edge: one anchor only
    local, _ = _local_blup(R, L)

    x = np.arange(n_cols)
    max_formula, max_gp, n_cells = 0.0, 0.0, 0
    for i in range(n_rows):
        obs = np.flatnonzero(np.isfinite(R[i]))
        mis = np.flatnonzero(~np.isfinite(R[i]))
        if mis.size == 0:
            continue
        pos = np.searchsorted(obs, mis)
        direct = np.empty(mis.size)
        for k, (t, p) in enumerate(zip(mis, pos)):
            if 0 < p < obs.size:
                a, b = obs[p - 1], obs[p]
                ra, rb = np.exp(-(t - a) / L[i]), np.exp(-(b - t) / L[i])
                den = 1 - ra ** 2 * rb ** 2
                direct[k] = (ra * (1 - rb ** 2) * R[i, a] + rb * (1 - ra ** 2) * R[i, b]) / den
            elif p == 0:
                direct[k] = np.exp(-(obs[0] - t) / L[i]) * R[i, obs[0]]
            else:
                direct[k] = np.exp(-(t - obs[-1]) / L[i]) * R[i, obs[-1]]
        max_formula = max(max_formula, np.abs(direct - local[i, mis]).max())
        K = np.exp(-np.abs(x[:, None] - x[None, :]) / L[i])
        gp = K[np.ix_(mis, obs)] @ np.linalg.solve(K[np.ix_(obs, obs)], R[i, obs])
        max_gp = max(max_gp, np.abs(gp - local[i, mis]).max())
        n_cells += mis.size
    out = {"cells_checked": int(n_cells),
           "max_abs_diff_vs_formula": float(max_formula),
           "max_abs_diff_vs_full_gaussian_conditioning": float(max_gp)}
    _write_json("two_anchor_check", out)
    return out
