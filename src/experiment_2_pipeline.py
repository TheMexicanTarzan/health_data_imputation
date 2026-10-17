"""
Experiment 2 Pipeline
=====================
Consolidates the model-fitting and evaluation half of ``experiment_2_dataset_1``
and ``experiment_2_dataset_2`` into one grid search.

The notebooks answer a single question -- *does knowing which latent group a
patient belongs to help impute their missing CGM readings?* -- but each answers
it at one point of the configuration space: Haar wavelets, level 5 (per-day) or
8 (aggregate), and a 2-component GMM.  This module sweeps that space instead,
over both datasets, and writes the resulting RMSEs to JSON.

What is swept
-------------
``WAVELET_BASES`` x ``WAVELET_LEVELS`` x ``CLUSTERING_KS``, crossed with the two
datasets, both values of ``per_day``, and both masking schemes.  The wavelet
basis and level enter through the *routing* features -- the leak-safe ``rc_log``
re-extraction that ``fit_gmm_routing`` clusters and that the residual space uses
as its dynamics block -- so they change which patients are routing-eligible and
what the GMM sees, not the masking or the ground truth.

Models evaluated (the notebooks' full comparison table)
-------------------------------------------------------
Cluster-agnostic -- no routing anywhere in the method:

    pooled            single IterativeImputer over the CGM columns
    covariate_mice    IterativeImputer over [CGM | covariates]
    residual_only     structural surface + two-anchor local BLUP, no MICE
    linear_interp     per-patient linear interpolation (baseline)
    twi               temporal Wasserstein imputation (per patient, no
                      cross-patient information at all)

Cluster-routed -- these are what the K grid exists to test:

    hard_cluster           per-cluster MICE, each patient takes their own
    soft_moe               responsibility-weighted mixture of the same
    residual_hard_cluster  the same routing question asked one layer down,
    residual_soft_moe      of the residual pipeline itself

Cluster-agnostic optimisation
-----------------------------
The five cluster-agnostic models never see ``k``, so recomputing them inside the
K loop is pure waste.  They are fitted **once per
(dataset, per_day, wavelet, level, mask_scheme) cell** and their RMSE is reused
for every K in that cell.  They cannot be hoisted all the way out to
"once per dataset": ``extract_routing_features`` drops patients whose masked
window has no segment reaching ``2 ** level``, so the routing-eligible patient
set is a function of the wavelet and level.  Every method in a cell is scored on
that same set -- which is the whole reason ``run_comparison`` restricts the
unrouted methods to it too -- so hoisting further would score the baselines on a
different, larger cohort and quietly break the like-for-like comparison.  With
``len(CLUSTERING_KS) = K``, this turns 9*K model fits per cell into 5 + 4*K.

Output
------
One JSON file per (dataset, per_day) combination:

    output_2/results_dataset_1_perday_true.json
    output_2/results_dataset_1_perday_false.json
    output_2/results_dataset_2_perday_true.json
    output_2/results_dataset_2_perday_false.json

Each file is ``{"meta": {...}, "results": [...]}`` where every record is
self-contained -- model name, every parameter behind it, and the RMSE -- so
``pd.json_normalize(payload["results"])`` gives a flat frame directly.

Usage
-----
    python -m src.experiment_2_pipeline
    python -m src.experiment_2_pipeline --wavelets haar db4 --levels 5 --ks 2 3
    python -m src.experiment_2_pipeline --datasets dataset_1 --no-twi --n-jobs 2
    python -m src.experiment_2_pipeline --quick        # smoke test, ~1 cell

Populate ``WAVELET_BASES`` / ``WAVELET_LEVELS`` / ``CLUSTERING_KS`` below, or
override any of them from the command line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager, redirect_stdout
from itertools import product
from pathlib import Path

# src.feature_engineering imports umap, which drags in tensorflow/torch (~17s
# and a wall of absl logging).  Silence it before that import happens -- it is
# paid once per spawned worker, so the noise would otherwise repeat n_jobs times.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import pywt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.feature_engineering import (
    pool_days_by_patient,
    segmented_dwt,
    segmented_energy_contributions,
)
from src.missingness_predictors import (
    build_demographic_predictors_ds2,
    build_hba1c_ds2,
)
from src.residual_imputation import (
    combine_local_and_model,
    prepare_residual_space,
    restore,
)
from src.cgm_imputation_comparison import (
    DEFAULT_DEMO_COLS,
    _sample_real_gap_lengths,
    build_covariate_matrix,
    combine_hard_cluster,
    combine_soft_moe,
    extract_patient_window,
    extract_routing_features,
    fit_cluster_imputers,
    fit_cluster_residual_contexts,
    fit_gmm_routing,
    get_cluster_candidates,
    get_residual_candidates,
    impute_covariate_conditioned,
    impute_linear_interp,
    impute_pooled,
    impute_residual_only,
    impute_twi,
    mask_observed_fraction,
)


# ---------------------------------------------------------------------------
# Grid configuration -- populate these three
# ---------------------------------------------------------------------------

WAVELET_BASES: list[str] = ['haar']#,'db5','db8']
WAVELET_LEVELS: list[int] = [5] #range(2,6)
CLUSTERING_KS: list[int] = range(2,200)


# ---------------------------------------------------------------------------
# Fixed experiment configuration (the notebooks' own settings)
# ---------------------------------------------------------------------------

DATASETS = ("dataset_1", "dataset_2")
PER_DAY_VALUES = (True, False)
MASK_SCHEMES = ("bernoulli", "gap")

N_DAYS = 7           # extract_patient_window: recorded day-rows per patient
MASK_FRAC = 0.2      # fraction of each row's observed cells removed
MAX_GAP = 10         # segmented_dwt: NaN run that forces a segment split
SEED = 42
N_SLOTS = 288        # five-minute slots in a day

# Below this many routing-eligible patients a cell is not worth fitting: the
# per-cluster regressions and the pooled residual estimates both need a cohort.
MIN_ELIGIBLE_PATIENTS = 20

CLUSTER_AGNOSTIC_MODELS = (
    "pooled", "covariate_mice", "residual_only", "linear_interp", "twi",
)
CLUSTER_ROUTED_MODELS = (
    "hard_cluster", "soft_moe", "residual_hard_cluster", "residual_soft_moe",
)

OUTPUT_DIR = REPO_ROOT / "output_2"

DATA_PATHS = {
    "dataset_1": {
        "demo": REPO_ROOT / "data" / "BDemoLifeDiabHxMgmt.txt",
        "lab": REPO_ROOT / "data" / "BSampleResults.txt",
        "cgm": REPO_ROOT / "data" / "dia_dia_hypo.csv",
    },
    "dataset_2": {
        "demo": REPO_ROOT / "data_2" / "tblAPtSummary.csv",
        "lab": REPO_ROOT / "data_2" / "tblALabHbA1c.csv",
        "cgm": REPO_ROOT / "data_2" / "dataset2cgm.csv",
    },
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

@contextmanager
def _quiet(enabled: bool = True):
    """
    Swallow stdout from the imputation library.

    Every helper in ``cgm_imputation_comparison`` narrates its dropped
    patients and excluded columns to stdout -- deliberate in a notebook, and
    thousands of interleaved lines from n_jobs workers here.  Warnings are
    left alone; only prints are suppressed.
    """
    if not enabled:
        yield
        return
    with open(os.devnull, "w", encoding="utf-8") as devnull, redirect_stdout(devnull):
        yield


def _json_default(obj):
    """numpy scalars and pandas index values are not JSON-serialisable."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.ndarray, pd.Index)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON-serialisable: {type(obj).__name__}")


def _clean_float(value) -> float | None:
    """NaN/inf are legal in numpy and not in JSON."""
    value = float(value)
    return value if np.isfinite(value) else None


# ---------------------------------------------------------------------------
# Dataset loading -- one bundle per (dataset, mask_scheme)
# ---------------------------------------------------------------------------

def _parse_lab_value(v):
    """
    Dataset 1's C-peptide is left-censored below the assay detection limit
    ("<0.017") for ~3 of 4 patients.  Substitute half the limit, the standard
    convention, so it can be a numeric covariate.  Mirrors the notebook.
    """
    if isinstance(v, str) and v.startswith("<"):
        return float(v[1:]) / 2
    return pd.to_numeric(v, errors="coerce")


def _load_dataset_1() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (df_dia_dia, covariates) -- covariates indexed by PtID."""
    paths = DATA_PATHS["dataset_1"]
    df_demo_life = pd.read_csv(paths["demo"], sep="|")
    df_sample_results = pd.read_csv(paths["lab"], sep="|")
    df_dia_dia = pd.read_csv(paths["cgm"])

    df_sample_wide = (
        df_sample_results
        .assign(Value=df_sample_results["Value"].apply(_parse_lab_value))
        .pivot_table(index="PtID", columns="Analyte", values="Value", aggfunc="first")
    )
    # build_covariate_matrix is what run_comparison calls for this dataset;
    # reindexing onto the full patient set here keeps the per-cell code able to
    # slice it down to whichever patients turn out routing-eligible.
    covariates = build_covariate_matrix(
        df_demo_life, df_sample_wide, df_demo_life["PtID"].unique(), DEFAULT_DEMO_COLS,
    )
    return df_dia_dia, covariates


def _load_dataset_2() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (df_dia_dia, covariates).

    Dataset 2's demographics file shares no column names with Dataset 1's --
    its age column is age *now*, not age at diagnosis -- so it bypasses
    ``build_covariate_matrix`` with a ready-made frame, exactly as the
    notebook does.
    """
    paths = DATA_PATHS["dataset_2"]
    df_demo_life = pd.read_csv(paths["demo"])
    df_sample_results = pd.read_csv(paths["lab"])
    df_dia_dia = pd.read_csv(paths["cgm"])

    demo_predictors, _coding_table = build_demographic_predictors_ds2(df_demo_life)
    df_sample_wide = build_hba1c_ds2(df_sample_results)
    covariates = (
        demo_predictors
        .assign(Gender=(demo_predictors["Gender"] == "M").astype(float))
        .join(df_sample_wide, how="left")
    )
    # IterativeImputer needs an all-numeric design matrix; ds2's predictors are
    # numeric once Gender is encoded, but coerce defensively rather than fail
    # several minutes into a grid.
    non_numeric = [c for c in covariates.columns
                   if not pd.api.types.is_numeric_dtype(covariates[c])]
    if non_numeric:
        warnings.warn(f"dropping non-numeric dataset_2 covariates: {non_numeric}")
        covariates = covariates.drop(columns=non_numeric)
    return df_dia_dia, covariates


DATASET_LOADERS = {"dataset_1": _load_dataset_1, "dataset_2": _load_dataset_2}


def build_dataset_bundles(dataset: str, mask_schemes, verbose: bool = False) -> dict:
    """
    Everything a grid cell needs from a dataset, with the raw CSVs released.

    The window and the mask depend on the dataset, the masking scheme and the
    seed -- never on ``per_day``, the wavelet, the level or K -- so they are
    built once here and shared by every cell of that dataset.  The raw
    ``df_dia_dia`` (90 MB for Dataset 2) is dropped before any worker process
    is forked, so what gets pickled out to the workers is the ~7 MB window
    rather than the source frame.

    Returns
    -------
    dict mapping mask_scheme -> payload dict consumed by :func:`run_grid_cell`.
    """
    df_dia_dia, covariates = DATASET_LOADERS[dataset]()

    with _quiet(not verbose):
        window = extract_patient_window(df_dia_dia, n_days=N_DAYS)
        gap_pool = (_sample_real_gap_lengths(df_dia_dia)
                    if "gap" in mask_schemes else None)

    bundles = {}
    for scheme in mask_schemes:
        with _quiet(not verbose):
            window_masked, mask = mask_observed_fraction(
                window, frac=MASK_FRAC, scheme=scheme, seed=SEED,
                gap_length_pool=gap_pool,
            )
        bundles[scheme] = {
            "dataset": dataset,
            "mask_scheme": scheme,
            "window": window,
            "window_masked": window_masked,
            "mask": mask,
            "covariates": covariates.reindex(window.index),
            # Scoring reads these once per model per cell; hoisting the numpy
            # views out of the DataFrames here keeps _score_overall to one
            # fancy-index and no DataFrame arithmetic.
            "truth_values": window.to_numpy(dtype=float),
            "mask_values": mask.to_numpy(dtype=bool),
            "row_position": pd.Series(np.arange(len(window.index)), index=window.index),
        }

    del df_dia_dia
    return bundles


# ---------------------------------------------------------------------------
# Routing features: the wavelet / level / per_day axis of the grid
# ---------------------------------------------------------------------------

def window_to_daily_long(window: pd.DataFrame, n_slots: int = N_SLOTS) -> pd.DataFrame:
    """
    Re-split a concatenated window into the one-row-per-patient-day frame that
    ``segmented_dwt(per_day=True)`` consumes.

    ``extract_patient_window`` lays each patient's ``n_days`` recorded days
    end-to-end into one row; this is the inverse, and it is what lets the
    per-day transform run on the *masked* window rather than on the raw
    recording -- the leak-safety property ``extract_routing_features`` exists
    to preserve.  Day labels are positions within the window (0..n_days-1), not
    the source frame's ``dia`` values, because the window took the first
    ``n_days`` *recorded* rows and their original labels are non-contiguous.

    One reshape over the whole cohort, no per-patient loop.
    """
    values = window.to_numpy(dtype=float)
    n_patients, total_steps = values.shape
    n_days = total_steps // n_slots
    if n_days < 1:
        raise ValueError(
            f"window is {total_steps} steps, shorter than one {n_slots}-slot day."
        )
    blocks = values[:, : n_days * n_slots].reshape(n_patients * n_days, n_slots)

    long = pd.DataFrame(blocks, columns=[f"CGM_{i:03d}" for i in range(n_slots)])
    long.insert(0, "PtID", np.repeat(np.asarray(window.index), n_days))
    long.insert(1, "dia", np.tile(np.arange(n_days), n_patients))
    return long


def compute_routing_features(
    window_masked: pd.DataFrame,
    wavelet: str,
    level: int,
    per_day: bool,
    max_gap: int = MAX_GAP,
    daily_long: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Leak-safe ``rc_log`` features from the masked window, either way up.

    ``per_day=False`` is exactly ``extract_routing_features``: one curve per
    patient over the whole concatenated window.  ``per_day=True`` follows the
    notebooks' Section 4 -- each patient-day is its own curve, decomposed on its
    own so no segment crosses midnight, then pooled back to one length-weighted
    row per patient because routing is a per-patient decision.

    Rows are filtered with ``np.isfinite`` rather than ``dropna``: a log-energy
    contribution is ``-inf`` when a curve's detail energy at some level is
    exactly zero (a perfectly flat stretch, which a single day can be), and that
    is just as unusable to a GMM as a NaN.  This is the notebooks' own ``keep``
    rule applied to the routing features.
    """
    if per_day:
        if daily_long is None:
            daily_long = window_to_daily_long(window_masked)
        dwt = segmented_dwt(
            window_masked, wavelet=wavelet, level=level, max_gap=max_gap,
            df_dia_dia=daily_long, per_day=True,
        )
        features = segmented_energy_contributions(pool_days_by_patient(dwt), log=True)
    else:
        features = extract_routing_features(
            window_masked, wavelet=wavelet, level=level, max_gap=max_gap,
        )

    if features.empty:
        return features
    return features[np.isfinite(features).all(axis=1)]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _score_overall(imputed: pd.DataFrame, payload: dict) -> dict:
    """
    Masked-cell RMSE, fully vectorised.

    The same quantity ``masked_rmse`` computes, without its per-patient python
    loop -- the grid only ever reports the pooled figure, and this is called
    once per model per cell.  A masked cell whose prediction is NaN (a column
    excluded for having zero observed values somewhere in the fit set) is
    dropped from the average rather than poisoning it, matching ``masked_rmse``;
    ``n_scored_cells`` against ``n_masked_cells`` is what makes that visible.
    """
    rows = payload["row_position"].reindex(imputed.index).dropna()
    if rows.empty:
        return {"rmse": None, "n_patients": 0, "n_masked_cells": 0, "n_scored_cells": 0}

    positions = rows.to_numpy(dtype=int)
    truth = payload["truth_values"][positions]
    cell_mask = payload["mask_values"][positions]
    pred = imputed.loc[rows.index, payload["window"].columns].to_numpy(dtype=float)

    scoreable = cell_mask & np.isfinite(pred)
    n_scored = int(scoreable.sum())
    if n_scored == 0:
        return {"rmse": None, "n_patients": 0,
                "n_masked_cells": int(cell_mask.sum()), "n_scored_cells": 0}

    squared_error = np.where(scoreable, (truth - pred) ** 2, 0.0)
    rmse = float(np.sqrt(squared_error.sum() / n_scored))
    return {
        "rmse": _clean_float(rmse),
        "n_patients": int(scoreable.any(axis=1).sum()),
        "n_masked_cells": int(cell_mask.sum()),
        "n_scored_cells": n_scored,
    }


# ---------------------------------------------------------------------------
# One grid cell
# ---------------------------------------------------------------------------

def run_grid_cell(
    payload: dict,
    per_day: bool,
    wavelet: str,
    level: int,
    ks,
    residual_space: bool = True,
    run_twi: bool = True,
    imputer_kw: dict | None = None,
    verbose: bool = False,
) -> list[dict]:
    """
    Every model at one (dataset, per_day, wavelet, level, mask_scheme) point.

    This is the parallel unit, and it is deliberately coarse: the five
    cluster-agnostic models are fitted once at the top and their RMSEs are
    emitted for the cell, then only the four routed models are refitted per K.
    Splitting the K loop across workers instead would either duplicate that
    shared work in every worker or require shipping fitted residual contexts
    between processes -- both worse than keeping one cell whole.

    Mirrors ``run_comparison``'s method definitions exactly; what it does not
    do is re-derive the window and mask, which the caller shares across cells.

    Returns
    -------
    list of flat, self-contained result records (JSON-ready).
    """
    imputer_kw = dict(imputer_kw or {})
    imputer_defaults = {"random_state": SEED, **imputer_kw}
    ks = list(ks)

    base = {
        "dataset": payload["dataset"],
        "mask_scheme": payload["mask_scheme"],
        "per_day": bool(per_day),
        "wavelet": wavelet,
        "level": int(level),
        "residual_space": bool(residual_space),
        "n_days": N_DAYS,
        "mask_frac": MASK_FRAC,
        "max_gap": MAX_GAP,
        "seed": SEED,
    }

    def _skip(reason: str) -> list[dict]:
        return [{**base, "model": None, "k": None, "rmse": None,
                 "status": "skipped", "reason": reason}]

    cell_start = time.perf_counter()
    window_masked = payload["window_masked"]

    # --- routing features: the only place wavelet / level / per_day enter ----
    try:
        with _quiet(not verbose):
            routing_features = compute_routing_features(
                window_masked, wavelet=wavelet, level=level, per_day=per_day,
            )
    except Exception as exc:                     # noqa: BLE001 -- one bad cell
        return [{**base, "model": None, "k": None, "rmse": None,
                 "status": "failed", "reason": f"routing features: {exc!r}"}]

    n_eligible = len(routing_features)
    if n_eligible < MIN_ELIGIBLE_PATIENTS:
        unit = "day" if per_day else "window"
        return _skip(
            f"only {n_eligible} routing-eligible patient(s) -- 2**{level} = "
            f"{2 ** level} steps is too deep for a masked {unit} to support"
        )

    eligible = routing_features.index
    window_masked_routed = window_masked.loc[eligible]
    covariates = payload["covariates"].reindex(eligible)
    cgm_cols = list(window_masked_routed.columns)
    base["n_eligible_patients"] = int(n_eligible)

    records: list[dict] = []

    try:
        with _quiet(not verbose):
            # --- shared residual space -------------------------------------
            # Built once and handed to every MICE-family method, so they differ
            # only in their routing strategy -- the point of the comparison.
            # It depends on the wavelet/level (routing_features are its
            # dynamics block) but not on k, so it lives above the K loop.
            context = None
            work = window_masked_routed
            seed_kw: dict = {}
            if residual_space:
                context = prepare_residual_space(
                    window_masked_routed, covariates, routing_features, seed=SEED,
                )
                work = context["residual"]
                seed_kw = {"seed": context["seed"]}

            def _finish(residual_out: pd.DataFrame) -> pd.DataFrame:
                """Hand off from local evidence to the model, then untransform."""
                if context is None:
                    return residual_out
                return restore(combine_local_and_model(residual_out, context), context)

            # --- cluster-agnostic models: fitted ONCE for the whole K grid ---
            agnostic: dict[str, pd.DataFrame] = {}
            timings: dict[str, float] = {}

            t0 = time.perf_counter()
            agnostic["pooled"] = _finish(impute_pooled(work, **seed_kw, **imputer_defaults))
            timings["pooled"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            agnostic["covariate_mice"] = _finish(impute_covariate_conditioned(
                work, covariates, cgm_cols, **seed_kw, **imputer_defaults))
            timings["covariate_mice"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            agnostic["linear_interp"] = impute_linear_interp(window_masked_routed)
            timings["linear_interp"] = time.perf_counter() - t0

            if context is not None:
                t0 = time.perf_counter()
                agnostic["residual_only"] = impute_residual_only(context)
                timings["residual_only"] = time.perf_counter() - t0

            if run_twi:
                t0 = time.perf_counter()
                agnostic["twi"] = impute_twi(window_masked_routed)
                timings["twi"] = time.perf_counter() - t0

        for name, imputed in agnostic.items():
            records.append({
                **base, "model": name, "k": None, "cluster_agnostic": True,
                "status": "ok", "fit_seconds": round(timings[name], 3),
                **_score_overall(imputed, payload),
            })
        del agnostic

        # --- cluster-routed models: the only thing that varies with K -------
        for k in ks:
            if k > n_eligible:
                records.append({**base, "model": None, "k": int(k), "rmse": None,
                                "status": "skipped",
                                "reason": f"k={k} exceeds {n_eligible} eligible patients"})
                continue
            k_start = time.perf_counter()
            try:
                with _quiet(not verbose):
                    routing = fit_gmm_routing(routing_features, k=k, random_state=SEED)
                    hard_labels = routing["hard_labels"]
                    responsibilities = routing["responsibilities"]

                    cluster_fit = fit_cluster_imputers(
                        work, hard_labels, **seed_kw, **imputer_defaults)
                    candidates = get_cluster_candidates(work, cluster_fit)
                    routed = {
                        "hard_cluster": _finish(combine_hard_cluster(candidates, hard_labels)),
                        "soft_moe": _finish(combine_soft_moe(candidates, responsibilities)),
                    }
                    del candidates, cluster_fit

                    if context is not None:
                        residual_contexts = fit_cluster_residual_contexts(
                            window_masked_routed, covariates, routing_features,
                            hard_labels, seed=SEED,
                        )
                        residual_candidates = get_residual_candidates(residual_contexts)
                        routed["residual_hard_cluster"] = combine_hard_cluster(
                            residual_candidates, hard_labels)
                        routed["residual_soft_moe"] = combine_soft_moe(
                            residual_candidates, responsibilities)
                        del residual_contexts, residual_candidates
            except Exception as exc:             # noqa: BLE001 -- one bad k
                records.append({**base, "model": None, "k": int(k), "rmse": None,
                                "status": "failed", "reason": repr(exc)})
                continue

            k_seconds = round(time.perf_counter() - k_start, 3)
            cluster_sizes = hard_labels.value_counts().sort_index().tolist()
            for name, imputed in routed.items():
                records.append({
                    **base, "model": name, "k": int(k), "cluster_agnostic": False,
                    "status": "ok", "fit_seconds": k_seconds,
                    "cluster_sizes": cluster_sizes,
                    **_score_overall(imputed, payload),
                })
            del routed

    except Exception as exc:                     # noqa: BLE001 -- one bad cell
        records.append({**base, "model": None, "k": None, "rmse": None,
                        "status": "failed", "reason": repr(exc)})

    cell_seconds = round(time.perf_counter() - cell_start, 3)
    for record in records:
        record["cell_seconds"] = cell_seconds
    return records


# ---------------------------------------------------------------------------
# Parallel dispatch
# ---------------------------------------------------------------------------

def _payload_nbytes(payload: dict) -> int:
    """Roughly what one worker receives, for the memory guard below."""
    total = 0
    for key in ("window", "window_masked", "mask", "covariates"):
        total += int(payload[key].memory_usage(deep=True).sum())
    total += payload["truth_values"].nbytes + payload["mask_values"].nbytes
    return total


def estimate_worker_bytes(payload: dict, max_k: int) -> float:
    """
    Peak resident bytes for one worker running the largest cell in the grid.

    Three terms, none of them a round number picked for comfort:

    * the payload itself (window, masked window, mask, covariates, and the
      numpy views scoring uses);
    * ``2K + 6`` window-sized frames -- ``get_cluster_candidates`` holds one
      imputed frame per cluster and ``fit_cluster_residual_contexts`` one
      residual context per cluster, so this term is linear in K, not constant;
    * ``n_features ** 2`` floats, twice.  ``make_imputer`` sets
      ``n_nearest_features``, and IterativeImputer then builds a dense
      absolute-correlation matrix over the columns to pick them.  At ~2000
      time-step columns that is ~32 MB a copy and it is easy to forget it
      scales with the *window length*, not the cohort size.

    Plus 1 GB of headroom for the interpreter, the imported stack (umap pulls
    in tensorflow and torch) and sklearn's own transient copies.
    """
    frame_bytes = int(payload["window"].memory_usage(deep=True).sum())
    n_features = payload["window"].shape[1]
    corr_bytes = n_features ** 2 * 8
    return (_payload_nbytes(payload)
            + frame_bytes * (2 * max(max_k, 1) + 6)
            + corr_bytes * 2
            + 1.0e9)


def safe_n_jobs(requested: int | None, payload: dict, max_k: int,
                n_tasks: int) -> int:
    """
    How many worker processes this machine can actually afford.

    Two things can go wrong with a naive ``n_jobs=-1`` here.  Memory: see
    :func:`estimate_worker_bytes` -- the peak grows with K and with the window
    length, so a grid that is fine at K=2 can exhaust the machine at K=12.
    Threads: IterativeImputer's per-column regressions call into BLAS, and
    P processes x T BLAS threads on an 8-thread machine thrashes --
    :func:`_dispatch` pins ``inner_max_num_threads=1`` for that half.

    Defaults to physical cores rather than logical ones: these fits are
    memory-bandwidth-bound, so hyperthread siblings contend instead of helping.
    """
    try:
        from joblib import cpu_count
        physical = cpu_count(only_physical_cores=True)
    except Exception:                            # noqa: BLE001
        physical = max(1, (os.cpu_count() or 2) // 2)

    n_jobs = physical if requested in (None, -1) else max(1, int(requested))
    n_jobs = min(n_jobs, max(1, n_tasks))
    if n_jobs <= 1:
        return 1

    per_worker = estimate_worker_bytes(payload, max_k)
    try:
        import psutil
        # Only three quarters of what is free right now: the parent process
        # keeps its own copy, and this reads whatever else is running.
        available = psutil.virtual_memory().available * 0.75
    except Exception:                            # noqa: BLE001
        return n_jobs

    affordable = max(1, int(available // max(per_worker, 1)))
    if affordable < n_jobs:
        print(f"    memory guard: {n_jobs} -> {affordable} worker(s) "
              f"(~{per_worker / 1e9:.1f} GB each, {available / 1e9:.1f} GB usable)")
    return min(n_jobs, affordable)


def _dispatch(tasks: list[tuple], n_jobs: int, verbose: bool) -> list[list[dict]]:
    """Run the cells, in parallel when that is worth it and safe."""
    if n_jobs == 1:
        return [run_grid_cell(*args, **kw) for args, kw in tasks]

    from joblib import Parallel, delayed
    try:
        from joblib import parallel_config
        ctx = parallel_config(backend="loky", inner_max_num_threads=1)
    except ImportError:                          # joblib < 1.3
        from joblib import parallel_backend
        ctx = parallel_backend("loky", inner_max_num_threads=1)

    with ctx:
        # One Parallel call for the whole (dataset, per_day) block: loky reuses
        # its worker pool, so the ~17s src.feature_engineering import
        # (umap -> tensorflow) is paid once per worker rather than once per cell.
        return Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0,
                        batch_size=1, pre_dispatch="2*n_jobs")(
            delayed(run_grid_cell)(*args, **kw) for args, kw in tasks
        )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_pipeline(
    wavelets, levels, ks, datasets=DATASETS, per_day_values=PER_DAY_VALUES,
    mask_schemes=MASK_SCHEMES, output_dir: Path = OUTPUT_DIR,
    residual_space: bool = True, run_twi: bool = True, n_jobs: int | None = None,
    imputer_kw: dict | None = None, verbose: bool = False,
) -> list[dict]:
    """
    The whole grid, one dataset at a time, writing JSON as each block finishes.

    Datasets are processed sequentially rather than in parallel so that only
    one cohort's frames are resident at a time -- Dataset 2's source CSV alone
    is 90 MB, and holding both while forking workers is exactly the memory
    bottleneck the parallelism is meant to avoid.  Within a dataset every cell
    is independent, and that is where the workers go.

    Returns every record from every file, so the caller can summarise across
    datasets.
    """
    wavelets, levels = list(wavelets), [int(x) for x in levels]
    ks = sorted({int(k) for k in ks})
    mask_schemes = list(mask_schemes)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    max_k = max(ks) if ks else 1
    n_agnostic = len(CLUSTER_AGNOSTIC_MODELS) - (0 if run_twi else 1)

    for dataset in datasets:
        print(f"\n{'=' * 78}\n{dataset}\n{'=' * 78}")
        t_load = time.perf_counter()
        bundles = build_dataset_bundles(dataset, mask_schemes, verbose=verbose)
        print(f"  loaded in {time.perf_counter() - t_load:.1f}s   "
              f"window {bundles[mask_schemes[0]]['window'].shape}   "
              f"schemes {list(bundles)}")

        for per_day in per_day_values:
            tasks = [
                ((bundles[scheme], per_day, wavelet, level, ks),
                 {"residual_space": residual_space, "run_twi": run_twi,
                  "imputer_kw": imputer_kw, "verbose": verbose})
                for scheme, wavelet, level in product(mask_schemes, wavelets, levels)
            ]
            print(f"\n  per_day={per_day}: {len(tasks)} cell(s) x {len(ks)} k-value(s)")
            print(f"    {n_agnostic} cluster-agnostic model(s) fitted once per cell "
                  f"instead of once per k ({len(ks)}x fewer fits for those)")
            workers = safe_n_jobs(n_jobs, bundles[mask_schemes[0]], max_k, len(tasks))
            print(f"    running on {workers} worker(s)")

            t_grid = time.perf_counter()
            per_cell = _dispatch(tasks, workers, verbose)
            elapsed = time.perf_counter() - t_grid

            records = [record for cell in per_cell for record in cell]
            path = output_dir / f"results_{dataset}_perday_{str(per_day).lower()}.json"
            _write_results(path, records, dataset, per_day, wavelets, levels, ks,
                           mask_schemes, residual_space, run_twi, elapsed)

            ok = sum(r["status"] == "ok" for r in records)
            print(f"    {elapsed:.1f}s   {ok} scored / {len(records)} record(s)"
                  f"   -> {path}")
            all_records.extend(records)

        del bundles

    return all_records


def _write_results(path: Path, records, dataset, per_day, wavelets, levels, ks,
                   mask_schemes, residual_space, run_twi, elapsed) -> None:
    """One self-describing JSON file per (dataset, per_day)."""
    payload = {
        "meta": {
            "dataset": dataset,
            "per_day": bool(per_day),
            "wavelet_bases": list(wavelets),
            "wavelet_levels": [int(x) for x in levels],
            "clustering_ks": [int(k) for k in ks],
            "mask_schemes": list(mask_schemes),
            "models": {
                "cluster_agnostic": [m for m in CLUSTER_AGNOSTIC_MODELS
                                     if run_twi or m != "twi"],
                "cluster_routed": list(CLUSTER_ROUTED_MODELS),
            },
            "residual_space": bool(residual_space),
            "n_days": N_DAYS, "mask_frac": MASK_FRAC, "max_gap": MAX_GAP,
            "seed": SEED, "metric": "RMSE (mg/dL) over artificially masked cells",
            "grid_seconds": round(float(elapsed), 1),
            "generated": pd.Timestamp.now().isoformat(timespec="seconds"),
        },
        "results": records,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _best(records, model: str) -> dict | None:
    scored = [r for r in records
              if r.get("model") == model and r.get("rmse") is not None]
    return min(scored, key=lambda r: r["rmse"]) if scored else None


def print_summary(records: list[dict]) -> None:
    """Console summary, with the best soft_moe configuration called out."""
    print("\n" + "=" * 78)
    print("RESULTS SUMMARY")
    print("=" * 78)

    scored = [r for r in records if r.get("rmse") is not None]
    skipped = [r for r in records if r.get("status") == "skipped"]
    failed = [r for r in records if r.get("status") == "failed"]
    print(f"  {len(scored)} scored configuration(s), "
          f"{len(skipped)} skipped, {len(failed)} failed")
    for record in failed[:5]:
        print(f"    FAILED  {record['wavelet']}/L{record['level']} "
              f"k={record['k']}: {record['reason']}")

    if scored:
        print("\n  best RMSE per model, across every dataset / per_day / scheme:")
        by_model: dict[str, dict] = {}
        for record in scored:
            best = by_model.get(record["model"])
            if best is None or record["rmse"] < best["rmse"]:
                by_model[record["model"]] = record
        for model, record in sorted(by_model.items(), key=lambda kv: kv[1]["rmse"]):
            k_text = "-" if record["k"] is None else str(record["k"])
            print(f"    {model:<22} {record['rmse']:7.3f}  "
                  f"{record['dataset']}  per_day={str(record['per_day']):<5} "
                  f"{record['mask_scheme']:<9} "
                  f"{record['wavelet']}/L{record['level']} k={k_text}")

    print("\n" + "-" * 78)
    print("BEST soft_moe CONFIGURATION (lowest RMSE across all runs)")
    print("-" * 78)
    best = _best(records, "soft_moe")
    if best is None:
        print("  no soft_moe configuration produced a scoreable RMSE.")
        return

    print(f"  RMSE             {best['rmse']:.4f} mg/dL")
    print(f"  dataset          {best['dataset']}")
    print(f"  per_day          {best['per_day']}")
    print(f"  mask_scheme      {best['mask_scheme']}")
    print(f"  wavelet basis    {best['wavelet']}")
    print(f"  wavelet level    {best['level']}")
    print(f"  clustering K     {best['k']}")
    print(f"  residual_space   {best['residual_space']}")
    print(f"  cluster sizes    {best.get('cluster_sizes')}")
    print(f"  scored on        {best['n_patients']} patient(s), "
          f"{best['n_scored_cells']} of {best['n_masked_cells']} masked cell(s)")
    print(f"  file             results_{best['dataset']}_perday_"
          f"{str(best['per_day']).lower()}.json")

    # The sibling routed method, so the two are not read as the same number.
    sibling = _best(records, "residual_soft_moe")
    if sibling is not None:
        print(f"\n  (for reference, best residual_soft_moe: {sibling['rmse']:.4f} "
              f"-- {sibling['dataset']}, per_day={sibling['per_day']}, "
              f"{sibling['mask_scheme']}, {sibling['wavelet']}/L{sibling['level']}, "
              f"k={sibling['k']})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _bool_arg(text: str) -> bool:
    """Strict true/false for --per-day, so a typo is an error not a silent False."""
    lowered = text.strip().lower()
    if lowered in ("true", "t", "1", "yes"):
        return True
    if lowered in ("false", "f", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")


def _validate(wavelets, levels, ks) -> None:
    """Fail before the first CSV read, not twenty minutes into the grid."""
    missing = [name for name, values in
               (("WAVELET_BASES", wavelets), ("WAVELET_LEVELS", levels),
                ("CLUSTERING_KS", ks)) if not values]
    if missing:
        raise SystemExit(
            f"nothing to sweep: {', '.join(missing)} is empty.\n"
            f"Populate it at the top of {Path(__file__).name}, or pass "
            f"--wavelets / --levels / --ks."
        )

    discrete = pywt.wavelist(kind="discrete")
    unknown = [w for w in wavelets if w not in set(discrete)]
    if unknown:
        raise SystemExit(
            f"unknown wavelet basis: {unknown}\n"
            f"pywt.wavelist(kind='discrete') has {len(discrete)} valid names, "
            f"e.g. {discrete[:8]}"
        )
    if any(int(level) < 1 for level in levels):
        raise SystemExit(f"wavelet levels must be >= 1, got {levels}")
    if any(int(k) < 1 for k in ks):
        raise SystemExit(f"clustering K must be >= 1, got {ks}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 2: wavelet x level x K grid search over both CGM datasets.")
    parser.add_argument("--wavelets", nargs="+", default=None,
                        help="override WAVELET_BASES (e.g. haar db4 sym4)")
    parser.add_argument("--levels", nargs="+", type=int, default=None,
                        help="override WAVELET_LEVELS")
    parser.add_argument("--ks", nargs="+", type=int, default=None,
                        help="override CLUSTERING_KS")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS))
    parser.add_argument("--per-day", nargs="+", type=_bool_arg,
                        default=list(PER_DAY_VALUES), metavar="true|false")
    parser.add_argument("--mask-schemes", nargs="+", default=list(MASK_SCHEMES),
                        choices=list(MASK_SCHEMES))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--n-jobs", type=int, default=None,
                        help="worker processes; default = physical cores, capped "
                             "by the memory guard. 1 runs in-process.")
    parser.add_argument("--max-iter", type=int, default=5,
                        help="IterativeImputer rounds (default 5, as the notebooks)")
    parser.add_argument("--no-twi", action="store_true",
                        help="skip Temporal Wasserstein Imputation (the slowest "
                             "cluster-agnostic model)")
    parser.add_argument("--raw-space", action="store_true",
                        help="the notebooks' ablation: fit the MICE family in raw "
                             "space instead of residual space")
    parser.add_argument("--verbose", action="store_true",
                        help="let the imputation library's own prints through")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: dataset_1, per_day=True, bernoulli, "
                             "haar/L5, k=2, no TWI")
    args = parser.parse_args(argv)

    wavelets = args.wavelets if args.wavelets is not None else WAVELET_BASES
    levels = args.levels if args.levels is not None else WAVELET_LEVELS
    ks = args.ks if args.ks is not None else CLUSTERING_KS
    datasets, per_day_values, mask_schemes = args.datasets, args.per_day, args.mask_schemes
    run_twi = not args.no_twi

    if args.quick:
        wavelets = (wavelets or ["haar"])[:1]
        levels = (levels or [5])[:1]
        ks = (ks or [2])[:1]
        datasets, per_day_values, mask_schemes = ["dataset_1"], [True], ["bernoulli"]
        run_twi = False

    _validate(wavelets, levels, ks)

    n_cells = (len(datasets) * len(per_day_values) * len(mask_schemes)
               * len(wavelets) * len(levels))
    n_agnostic = len(CLUSTER_AGNOSTIC_MODELS) - (0 if run_twi else 1)
    n_fits = n_cells * (n_agnostic + len(CLUSTER_ROUTED_MODELS) * len(set(ks)))
    naive_fits = n_cells * (n_agnostic + len(CLUSTER_ROUTED_MODELS)) * len(set(ks))

    print("=" * 78)
    print("EXPERIMENT 2 -- wavelet x level x K grid search")
    print("=" * 78)
    print(f"  wavelet bases    {list(wavelets)}")
    print(f"  wavelet levels   {list(levels)}")
    print(f"  clustering Ks    {sorted(set(ks))}")
    print(f"  datasets         {datasets}")
    print(f"  per_day          {per_day_values}")
    print(f"  mask schemes     {mask_schemes}")
    print(f"  cells            {n_cells}")
    print(f"  model fits       {n_fits}  "
          f"({naive_fits} without the cluster-agnostic hoist)")

    t0 = time.perf_counter()
    records = run_pipeline(
        wavelets, levels, ks, datasets=datasets, per_day_values=per_day_values,
        mask_schemes=mask_schemes, output_dir=Path(args.output_dir),
        residual_space=not args.raw_space, run_twi=run_twi, n_jobs=args.n_jobs,
        imputer_kw={"max_iter": args.max_iter}, verbose=args.verbose,
    )
    elapsed = time.perf_counter() - t0

    print_summary(records)
    print(f"\n  wall-clock: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  JSON written to {Path(args.output_dir)}")


if __name__ == "__main__":
    main()
