"""Loading of the two cohorts."""

from __future__ import annotations

import os
import warnings
from contextlib import contextmanager, redirect_stdout

import pandas as pd

from src.covariates import build_demographic_predictors_ds2, build_hba1c_ds2
from src.imputers import DEFAULT_DEMO_COLS, build_covariate_matrix
from src.paths import REPO_ROOT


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


@contextmanager
def _quiet(enabled: bool = True):
    """Swallow stdout from the imputation library."""
    if not enabled:
        yield
        return
    with open(os.devnull, "w", encoding="utf-8") as devnull, redirect_stdout(devnull):
        yield


def _parse_lab_value(v):
    """Left-censored values ("<x") become x/2."""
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
    covariates = build_covariate_matrix(
        df_demo_life, df_sample_wide, df_demo_life["PtID"].unique(), DEFAULT_DEMO_COLS,
    )
    return df_dia_dia, covariates


def _load_dataset_2() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (df_dia_dia, covariates)."""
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
    non_numeric = [c for c in covariates.columns
                   if not pd.api.types.is_numeric_dtype(covariates[c])]
    if non_numeric:
        warnings.warn(f"dropping non-numeric dataset_2 covariates: {non_numeric}")
        covariates = covariates.drop(columns=non_numeric)
    return df_dia_dia, covariates


DATASET_LOADERS = {"dataset_1": _load_dataset_1, "dataset_2": _load_dataset_2}
