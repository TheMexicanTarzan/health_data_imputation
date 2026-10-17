"""
Demographic Assumption Verification
====================================
Statistical tests for whether DWT-derived CGM features (e.g. the output of
:func:`src.feature_engineering.segmented_mean_coefficient` or
:func:`segmented_energy_contributions`) differ across patient demographics
— categorical (Gender) and continuous (age at T1D diagnosis). Used to check
whether demographic strata warrant separate modelling before clustering or
imputation, versus pooling all patients together.

Pipeline
--------
    verify_assumptions
        -> _load_and_merge_demographics
        -> verify_categorical_significance   (Gender)
        -> verify_continuous_significance    (T1DDiagAge)
        -> find_continuous_thresholds        (T1DDiagAge)
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.tree import DecisionTreeRegressor, _tree
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multitest import fdrcorrection

_DEFAULT_DEMO_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "BDemoLifeDiabHxMgmt.txt"
)


def _load_and_merge_demographics(
    X_features: pd.DataFrame,
    demo_path: str | None = None,
    age_col: str = "T1DDiagAge",
    sep: str = "|",
) -> pd.DataFrame:
    """
    Merge a DWT feature matrix with patient demographics.

    Parameters
    ----------
    X_features : DataFrame
        One row per patient, indexed by PtID. Rows that are all-NaN
        (patients with no usable DWT segment) are dropped before merging.
    demo_path : str or None
        Path to the demographics file. Defaults to the copy under
        ``data/`` at the repo root, resolved relative to this file so the
        pipeline works regardless of the caller's working directory.
    age_col : str
        Name of the continuous age column to pull from the demographics
        file (default "T1DDiagAge", age at T1D diagnosis). Dataset 2's
        demographics file has no such column; pass "AgeAsOfRandDt" (age
        at randomization) there instead.
    sep : str
        Field separator for demo_path (default "|"). Dataset 2's
        demographics file is comma-separated; pass "," there.

    Returns
    -------
    DataFrame indexed by PtID, with X_features' columns plus "Gender" and
    age_col. Patients missing either demographic field, or absent from
    the demographics file, are dropped.
    """
    if demo_path is None:
        demo_path = _DEFAULT_DEMO_PATH

    df_demo = pd.read_csv(
        demo_path, sep=sep, usecols=["PtID", "Gender", age_col]
    )

    df_merged = (
        X_features.dropna(how="all")
        .rename_axis("PtID")
        .reset_index()
        .merge(df_demo, on="PtID", how="inner")
        .dropna(subset=["Gender", age_col])
        .set_index("PtID")
    )

    return df_merged


def verify_categorical_significance(
    df_merged: pd.DataFrame,
    feature_cols: list,
    categorical_col: str,
) -> dict:
    """
    Test whether DWT features differ across the groups of a categorical
    demographic (e.g. Gender).

    Runs one multivariate MANOVA across all features jointly for an
    overall significance test, then a univariate Kruskal-Wallis H-test
    per feature (robust to the non-normal, heteroscedastic distributions
    typical of DWT coefficients; supports 2 or more groups), with FDR
    correction across features.

    Parameters
    ----------
    df_merged : DataFrame
        Output of :func:`_load_and_merge_demographics` (or equivalent),
        containing feature_cols and categorical_col.
    feature_cols : list of str
        DWT feature columns to test (e.g. "cD_8", ..., "cD_1").
    categorical_col : str
        Grouping column (2 or more groups supported).

    Returns
    -------
    dict with:
        "manova" : DataFrame — the MANOVA stat table (Wilks' lambda,
            Pillai's trace, etc.) for categorical_col.
        "univariate" : DataFrame indexed by feature_cols, with columns
            "H_statistic", "p_value", "p_value_fdr", "significant_fdr"
            (Benjamini-Hochberg FDR at alpha=0.05).
    """
    formula = f"{' + '.join(feature_cols)} ~ {categorical_col}"
    manova = MANOVA.from_formula(formula, data=df_merged)
    manova_stats = manova.mv_test().results[categorical_col]["stat"]

    h_stats, p_values = [], []
    for col in feature_cols:
        groups = [g[col].to_numpy() for _, g in df_merged.groupby(categorical_col)]
        stat, p = kruskal(*groups)
        h_stats.append(stat)
        p_values.append(p)

    reject, p_fdr = fdrcorrection(p_values)

    univariate = pd.DataFrame(
        {
            "H_statistic": h_stats,
            "p_value": p_values,
            "p_value_fdr": p_fdr,
            "significant_fdr": reject,
        },
        index=pd.Index(feature_cols, name="feature"),
    )

    return {"manova": manova_stats, "univariate": univariate}


def verify_continuous_significance(
    df_merged: pd.DataFrame,
    feature_cols: list,
    continuous_col: str,
) -> pd.DataFrame:
    """
    Spearman correlation between a continuous demographic and each DWT
    feature, with FDR correction across features.

    Parameters
    ----------
    df_merged : DataFrame
        Output of :func:`_load_and_merge_demographics` (or equivalent).
    feature_cols : list of str
        DWT feature columns to test.
    continuous_col : str
        Continuous demographic column (e.g. "T1DDiagAge").

    Returns
    -------
    DataFrame indexed by feature_cols, with columns "spearman_r",
    "p_value", "p_value_fdr", "significant_fdr" (Benjamini-Hochberg FDR
    at alpha=0.05).
    """
    rhos, p_values = [], []
    for col in feature_cols:
        rho, p = spearmanr(df_merged[continuous_col], df_merged[col])
        rhos.append(rho)
        p_values.append(p)

    reject, p_fdr = fdrcorrection(p_values)

    return pd.DataFrame(
        {
            "spearman_r": rhos,
            "p_value": p_values,
            "p_value_fdr": p_fdr,
            "significant_fdr": reject,
        },
        index=pd.Index(feature_cols, name="feature"),
    )


def find_continuous_thresholds(
    df_merged: pd.DataFrame,
    feature_cols: list,
    continuous_col: str,
    max_depth: int = 2,
) -> dict:
    """
    Find data-driven thresholds on a continuous demographic that
    partition the cohort by DWT pattern.

    Fits a DecisionTreeRegressor with continuous_col as the sole input
    and feature_cols (jointly) as the multivariate target, so each split
    point is chosen to best separate patients by their DWT profile rather
    than by an arbitrary bin on continuous_col. The tree's internal split
    values are taken as candidate thresholds; each is then validated by
    splitting the cohort at that value and running a two-group MANOVA on
    feature_cols.

    Parameters
    ----------
    df_merged : DataFrame
        Output of :func:`_load_and_merge_demographics` (or equivalent).
    feature_cols : list of str
        DWT feature columns forming the regression target.
    continuous_col : str
        Continuous demographic column to threshold (e.g. "T1DDiagAge").
    max_depth : int
        Depth of the fitted tree, capping the number of candidate
        thresholds at 2 ** max_depth - 1 (default 2).

    Returns
    -------
    dict with:
        "thresholds" : sorted list of candidate split values on
            continuous_col.
        "validation" : dict mapping each threshold to the MANOVA stat
            table (DataFrame) for the low/high split it induces.
    """
    X = df_merged[[continuous_col]].to_numpy()
    Y = df_merged[feature_cols].to_numpy()

    tree = DecisionTreeRegressor(max_depth=max_depth, random_state=0).fit(X, Y)
    tree_ = tree.tree_
    thresholds = sorted(
        float(tree_.threshold[i])
        for i in range(tree_.node_count)
        if tree_.feature[i] != _tree.TREE_UNDEFINED
    )

    validation = {}
    for threshold in thresholds:
        df_split = df_merged.copy()
        df_split["_group"] = np.where(
            df_split[continuous_col].to_numpy() <= threshold, "low", "high"
        )
        formula = f"{' + '.join(feature_cols)} ~ _group"
        manova = MANOVA.from_formula(formula, data=df_split)
        validation[threshold] = manova.mv_test().results["_group"]["stat"]

    return {"thresholds": thresholds, "validation": validation}


def summarize_assumptions(
    assumptions: dict,
    manova_stat: str | None = "Wilks' lambda",
) -> dict:
    """
    Collapse per-feature-space :func:`verify_assumptions` outputs into
    three side-by-side comparison tables.

    Replaces the pattern of pulling each space's result out one at a time
    (``assumptions['rc']['gender']['manova']``, then ``['rc_log']``, ...),
    which makes it easy to compare a space against itself but hard to
    compare spaces against each other — and easy to omit one space's
    result entirely without it being visible.

    Parameters
    ----------
    assumptions : dict
        Maps a feature-space name to that space's :func:`verify_assumptions`
        output, e.g. ``{"rc": ..., "rc_log": ..., "mc": ...}``.
    manova_stat : str or None
        Which MANOVA statistic to keep, since all four test the same null
        and agree to ~3 decimal places here. Default "Wilks' lambda"; pass
        None to keep all four. A name that matches nothing falls back to
        keeping all four rather than returning an empty table.

    Returns
    -------
    dict with three DataFrames, each indexed by feature space in the order
    given by *assumptions*:
        "gender_manova" : multivariate Gender test per space.
        "gender_univariate" : per-feature Kruskal-Wallis + FDR, indexed
            (space, feature).
        "age_continuous" : per-feature Spearman + FDR, indexed
            (space, feature).
    """
    names = list(assumptions)

    manova = pd.concat(
        [assumptions[name]["gender"]["manova"] for name in names],
        keys=names,
        names=["space", "statistic"],
    )
    if manova_stat is not None:
        keep = manova.index.get_level_values("statistic") == manova_stat
        if keep.any():
            manova = manova[keep].droplevel("statistic")

    gender_univariate = pd.concat(
        [assumptions[name]["gender"]["univariate"] for name in names],
        keys=names,
        names=["space", "feature"],
    )

    age_continuous = pd.concat(
        [assumptions[name]["age_continuous"] for name in names],
        keys=names,
        names=["space", "feature"],
    )

    return {
        "gender_manova": manova,
        "gender_univariate": gender_univariate,
        "age_continuous": age_continuous,
    }


def verify_assumptions(
    X_features: pd.DataFrame,
    demo_path: str | None = None,
    age_col: str = "T1DDiagAge",
    sep: str = "|",
) -> dict:
    """
    Run the full demographic-assumption pipeline on a DWT feature matrix.

    Merges X_features with patient demographics, then tests whether the
    features differ by Gender (categorical) and by a continuous age
    variable, including data-driven age thresholds.

    Parameters
    ----------
    X_features : DataFrame
        One row per patient, indexed by PtID (e.g. the output of
        :func:`src.feature_engineering.segmented_mean_coefficient` or
        :func:`segmented_energy_contributions`).
    demo_path : str or None
        Path to the demographics file. Defaults to the copy under
        ``data/`` at the repo root.
    age_col : str
        Name of the continuous age column (default "T1DDiagAge", age at
        T1D diagnosis). Dataset 2's demographics file has no such column;
        pass "AgeAsOfRandDt" (age at randomization) there instead.
    sep : str
        Field separator for demo_path (default "|"; dataset 2's
        demographics file is comma-separated).

    Returns
    -------
    dict with:
        "merged_data" : DataFrame — the merged feature + demographic table.
        "gender" : dict — output of :func:`verify_categorical_significance`
            for "Gender".
        "age_continuous" : DataFrame — output of
            :func:`verify_continuous_significance` for age_col.
        "age_thresholds" : dict — output of
            :func:`find_continuous_thresholds` for age_col.
    """
    df_merged = _load_and_merge_demographics(
        X_features, demo_path=demo_path, age_col=age_col, sep=sep
    )
    feature_cols = list(X_features.columns)

    return {
        "merged_data": df_merged,
        "gender": verify_categorical_significance(df_merged, feature_cols, "Gender"),
        "age_continuous": verify_continuous_significance(
            df_merged, feature_cols, age_col
        ),
        "age_thresholds": find_continuous_thresholds(
            df_merged, feature_cols, age_col
        ),
    }
