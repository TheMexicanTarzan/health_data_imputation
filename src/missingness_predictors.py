"""
Curated demographic/behavioural predictors for the MCAR-vs-MAR analysis.

`BDemoLifeDiabHxMgmt` has 127 columns for 201 patients, and the great
majority of them cannot be fed to a regression as they sit. Four distinct
problems, each needing a different fix:

1. **Checkbox indicators.** ~45 columns (`SHFac*`, `BGTestAff*`,
   `BolusDec*`, `Ins{Priv,Gov,...}`) store `1` for "ticked" and NaN for
   "not ticked". NaN here is data, not absence of it -- median-imputing
   such a column fills every NaN with 1 and produces a constant, which
   silently makes the design matrix rank-deficient.
2. **Companion flags.** ~20 `*Unk` / `*NoAns` / `*None` columns are skip
   codes for a partner column rather than predictors. Two of them carry
   real information: `DaysWkDrinkAlcNone=1` means "0 drinking days", which
   recovers 76 patients that would otherwise be missing.
3. **Ordinal text.** Counts and frequencies are stored as strings with
   banded levels (`'5 - 9'`, `'>19'`, `'3-<6 months ago'`). One-hot
   encoding them throws away the ordering and spends 5-7 degrees of
   freedom apiece on a cohort of ~190.
4. **Near-degenerate columns.** `Race` is 191/201 White, `Ethnicity`
   194/201 not-Hispanic, `NativeEng` 195/201 yes. These do not carry
   estimable effects; they cause separation.

This module resolves all four against an explicit, hand-written spec
(:data:`PREDICTOR_SPEC`) rather than a type-sniffing heuristic, and emits
an audit trail alongside the predictors saying what happened to every one
of the 127 source columns and why -- which is the part a reviewer asks
about first.

It then supplies the tests themselves: a per-predictor screen with FDR
control (:func:`screen_predictors`), a quadratic-term test for the
predictors that can support one (:func:`test_quadratic`), and a
parsimonious confirmatory fit (:func:`fit_multivariable`).

**On dispersion.** The regressed targets (`pct_missing`,
`longest_gap_frac`, `frag_frac`) are continuous proportions, not counts of
Bernoulli trials. A Binomial GLM at the default fixed `scale=1` therefore
asserts a mean-variance relationship the data has no reason to obey, and
its standard errors are wrong by an unknown factor. Every fit here
defaults to `scale="X2"` -- quasi-binomial, dispersion estimated from the
Pearson chi-square -- and the deviance-difference tests are F tests
scaled by that dispersion rather than chi-square LR tests, which is the
corresponding quasi-likelihood form. Pass ``scale=1.0`` to reproduce the
fixed-scale behaviour of
:func:`~src.feature_engineering.analyze_missingness_dependence`.

**On the response family.** The same screen/quadratic/confirmatory
machinery is reused on targets that are *not* proportions -- the CGM value
summaries from :func:`~src.feature_engineering.compute_dia_value_features`,
which are unbounded mg/dL quantities. Every test therefore takes
``family=``, defaulting to ``"binomial"``; pass ``"gaussian"`` for those.
Only the link and the mean-variance assumption change -- the joint Wald
test, the BH correction, and the deviance-difference F test are the same
procedure in both cases.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor


# --------------------------------------------------------------------------
# Coding maps for the ordinal text columns
# --------------------------------------------------------------------------

# Years of schooling completed. "Some college but no degree" and "Associate
# Degree" both map to 14: they represent the same amount of time enrolled,
# which is what this scale measures.
_EDU_YEARS = {
    "7th or 8th Grade": 8.0,
    "9th Grade": 9.0,
    "11th Grade": 11.0,
    "12th Grade - no diploma": 12.0,
    "High school graduate/diploma/GED": 12.0,
    "Some college but no degree": 14.0,
    "Associate Degree": 14.0,
    "Bachelor's Degree": 16.0,
    "Master's Degree": 18.0,
    "Professional Degree": 20.0,
    "Doctorate Degree": 20.0,
}

# Band midpoints in $1000s. The open-ended top band ("$200,000 or more")
# has no midpoint; 250 is the conventional 1.25x-the-floor stand-in.
_INCOME_MIDPOINT = {
    "Less than $25,000": 12.5,
    "$25,000 - $35,000": 30.0,
    "$35,000 - less than $50,000": 42.5,
    "$50,000 - less than $75,000": 62.5,
    "$75,000 - less than $100,000": 87.5,
    "$100,000 - less than $200,000": 150.0,
    "$200,000 or more": 250.0,
}

# Severe-hypoglycaemia event counts, banded above 4. Midpoints for the
# closed bands; 25 for the open ">19" top band.
_SH_COUNT = {
    "0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0,
    "5 - 9": 7.0, "10 - 19": 14.5, ">19": 25.0,
}

# Years since the most recent severe hypoglycaemia event, band midpoints.
# (The cohort contains no "1-<2 years ago" responses.)
_LAST_SH_YEARS = {
    "<3 months ago": 0.125,
    "3-<6 months ago": 0.375,
    "6-<12 months ago": 0.75,
    "2-<3 years ago": 2.5,
    "3-<5 years ago": 4.0,
    "5-<10 years ago": 7.5,
    ">10 years": 12.0,
}

# Standard 5-point Likert frequency scale, ascending.
_LIKERT_5 = {
    "Never": 0.0, "Rarely": 1.0, "Sometimes": 2.0,
    "Most of the time": 3.0, "Always": 4.0,
}

# Missed insulin doses expressed as an approximate rate per week, so the
# spacing between levels reflects the actual frequency difference rather
# than their ordinal position (the gap between "almost never" and "less
# than monthly" is nothing like the gap between "3-4 a week" and "daily").
_MISS_DOSE_PER_WEEK = {
    "Almost never": 0.0,
    "Less than once a month": 0.12,
    "Less than once a week": 0.5,
    "1 to 2 times a week": 1.5,
    "3 to 4 times a week": 3.5,
    "At least once a day": 7.0,
}

# Meal-bolus timing collapsed to a single contrast. As six nominal levels
# it is undersized -- the smallest holds 5 patients -- but the clinically
# meaningful split is binary anyway: the bolus goes in before the food or
# it does not. 136 patients vs 65 on this coding.
_PRE_MEAL_BOLUS = (
    "Given at least several minutes before meal",
    "Given immediately before meal",
)

# Note the double space in "3 or  more years" -- it is in the source data.
_PUMP_USE_YEARS = {
    "Less than 1 year": 0.5, "1 year": 1.0, "2 years": 2.0,
    "3 or  more years": 4.0,
}

# Checkbox families collapsed to counts. A "none of these" tick means the
# count is zero, so those members are excluded from the sum rather than
# counted as one more factor.
_CHECKBOX_FAMILIES = {
    "n_sh_factors": dict(
        prefix="SHFac", exclude=("SHFacNone",), skip_prefix="SHFacRec",
        block="D. Self-management", label="count of severe-hypo contributing factors ticked"),
    "n_sh_recent_factors": dict(
        prefix="SHFacRec", exclude=("SHFacRecNone",), skip_prefix=None,
        block="B. Diabetes history", label="count of factors ticked for the most recent severe-hypo event"),
    "n_bg_test_barriers": dict(
        prefix="BGTestAff", exclude=(), skip_prefix=None,
        block="D. Self-management", label="count of stated barriers to blood-glucose testing"),
    "n_bolus_methods": dict(
        prefix="BolusDec", exclude=(), skip_prefix=None,
        block="C. Treatment & device", label="count of methods used to decide a meal bolus"),
    "n_bolus_highbg_methods": dict(
        prefix="BolusHighBG", exclude=(), skip_prefix=None,
        block="C. Treatment & device", label="count of methods used to correct a high glucose"),
}


# --------------------------------------------------------------------------
# The predictor spec
# --------------------------------------------------------------------------

def _ordinal(col, mapping):
    """Map an ordinal text column onto its numeric scale; unlisted -> NaN."""
    return lambda df: df[col].map(mapping).astype(float)


def _binary(col, positive):
    """1 where the column equals `positive`, 0 elsewhere, NaN preserved."""
    def f(df):
        s = df[col]
        return pd.Series(
            np.where(s.isna(), np.nan, (s == positive).astype(float)),
            index=df.index, dtype=float,
        )
    return f


def _checkbox(col):
    """A tick-or-nothing column: 1 where ticked, 0 where not. Never NaN."""
    return lambda df: df[col].notna().astype(float)


def _passthrough(col):
    return lambda df: pd.to_numeric(df[col], errors="coerce")


def _drink_days_per_month(df):
    """
    `DaysWkDrinkAlc` despite its name records drinking days per *month*:
    it ranges to 30 with a mode at exactly 30, which is impossible on a
    weekly scale. Renamed accordingly rather than silently carried under a
    misleading label. `DaysWkDrinkAlcNone` marks the teetotallers, whose
    value is a genuine 0 rather than a missing response -- folding it in
    takes coverage from 124/201 to 200/201.
    """
    days = pd.to_numeric(df["DaysWkDrinkAlc"], errors="coerce")
    return days.where(df["DaysWkDrinkAlcNone"].isna(), 0.0)


def _num_sh_last_year(df):
    """
    `NumSHLastYr` is NaN for the 33 patients reporting no severe hypo ever
    (`NumSHSinceT1DDiag == "0"`). For them "how many in the last year" is
    deterministically 0, not unknown -- filling it is arithmetic, not
    imputation, and it takes coverage to 201/201.
    """
    n = df["NumSHLastYr"].map(_SH_COUNT).astype(float)
    return n.where(df["NumSHSinceT1DDiag"] != "0", 0.0)


def _meter_checks_per_day(df):
    """Stored as text; the single "> 19" response is coded as 20."""
    return pd.to_numeric(
        df["NumMeterCheckDay"].replace({"> 19": "20"}), errors="coerce"
    )


# Each entry: the output column, where it comes from, which block it
# belongs to, how it is coded, and whether it is structurally undefined
# for part of the cohort ("conditional" -- see build_demographic_predictors).
PREDICTOR_SPEC = [
    # --- A. Demographic / socioeconomic ---
    dict(name="Gender", source="Gender", block="A. Demographic", kind="nominal",
         coding="as-is (F/M)", fn=lambda df: df["Gender"]),
    dict(name="EduYears", source="EduLevel", block="A. Demographic", kind="ordinal",
         coding="11 levels -> years of schooling", fn=_ordinal("EduLevel", _EDU_YEARS)),
    dict(name="IncomeMidK", source="AnnualInc", block="A. Demographic", kind="ordinal",
         coding="7 bands -> midpoint in $1000s", fn=_ordinal("AnnualInc", _INCOME_MIDPOINT)),
    dict(name="Partnered", source="MaritalStatus", block="A. Demographic", kind="binary",
         coding="Married or Living together = 1, else 0",
         fn=lambda df: pd.Series(
             np.where(df["MaritalStatus"].isna(), np.nan,
                      df["MaritalStatus"].isin(["Married", "Living together"]).astype(float)),
             index=df.index, dtype=float)),
    dict(name="LiveAlone", source="LiveAlone", block="A. Demographic", kind="binary",
         coding="Yes = 1", fn=_binary("LiveAlone", "Yes")),
    dict(name="HasPrivateIns", source="InsPriv", block="A. Demographic", kind="binary",
         coding="checkbox: ticked = 1", fn=_checkbox("InsPriv")),
    dict(name="HasGovIns", source="InsGov", block="A. Demographic", kind="binary",
         coding="checkbox: ticked = 1", fn=_checkbox("InsGov")),

    # --- B. Diabetes history & severity ---
    dict(name="T1DDiagAge", source="T1DDiagAge", block="B. Diabetes history", kind="numeric",
         coding="as-is (years)", fn=_passthrough("T1DDiagAge")),
    dict(name="NumSHEver", source="NumSHSinceT1DDiag", block="B. Diabetes history", kind="ordinal",
         coding="8 banded levels -> midpoint count",
         fn=_ordinal("NumSHSinceT1DDiag", _SH_COUNT)),
    dict(name="NumSHLastYr", source=("NumSHLastYr", "NumSHSinceT1DDiag"),
         block="B. Diabetes history", kind="ordinal",
         coding="8 banded levels -> midpoint count; 0 where no SH ever",
         fn=_num_sh_last_year),
    dict(name="n_sh_recent_factors", source="SHFacRec* (13)", block="B. Diabetes history",
         kind="count", coding="checkbox family -> count", fn=None),
    dict(name="YearsSinceLastSH", source="LastSH", block="B. Diabetes history", kind="ordinal",
         coding="7 recency bands -> midpoint in years",
         fn=_ordinal("LastSH", _LAST_SH_YEARS),
         conditional="undefined for patients with no severe hypo ever"),
    dict(name="LastSHWasSevere", source="LastSHSeverity", block="B. Diabetes history", kind="binary",
         coding="seizure/loss of consciousness = 1",
         fn=_binary("LastSHSeverity", "Seizure or loss of consciousness occurred"),
         conditional="undefined for patients with no severe hypo ever"),

    # --- C. Treatment & device ---
    dict(name="InsDeliveryMethod", source="InsDeliveryMethod", block="C. Treatment & device",
         kind="nominal", coding="as-is (Pump/Injections)", fn=lambda df: df["InsDeliveryMethod"]),
    dict(name="UnitsInsTotal", source="UnitsInsTotal", block="C. Treatment & device", kind="numeric",
         coding="as-is (units/day)", fn=_passthrough("UnitsInsTotal")),
    dict(name="UnitsInsBasal", source="UnitsInsBasalOrLongAct", block="C. Treatment & device",
         kind="numeric", coding="as-is (units/day)", fn=_passthrough("UnitsInsBasalOrLongAct")),
    dict(name="NumBolusPerDay", source="NumPumpBolusOrShortAct", block="C. Treatment & device",
         kind="numeric", coding="as-is (boluses/day)", fn=_passthrough("NumPumpBolusOrShortAct")),
    dict(name="InsulinInfoSource", source="InsulinInfoSource", block="C. Treatment & device",
         kind="nominal", coding="as-is (Self report/Pump download)",
         fn=lambda df: df["InsulinInfoSource"]),
    dict(name="n_bolus_methods", source="BolusDec* (5)", block="C. Treatment & device",
         kind="count", coding="checkbox family -> count", fn=None),
    dict(name="n_bolus_highbg_methods", source="BolusHighBG* (4)", block="C. Treatment & device",
         kind="count", coding="checkbox family -> count", fn=None),
    dict(name="PumpUseYears", source="PumpUseLen", block="C. Treatment & device", kind="ordinal",
         coding="4 bands -> midpoint in years", fn=_ordinal("PumpUseLen", _PUMP_USE_YEARS),
         conditional="asked of pump users only"),

    # --- D. Self-management engagement ---
    dict(name="MeterChecksPerDay", source="NumMeterCheckDay", block="D. Self-management",
         kind="numeric", coding="text -> numeric (top band -> 20)", fn=_meter_checks_per_day),
    dict(name="ChkBGPriBolus", source="ChkBldSugPriBolus", block="D. Self-management",
         kind="ordinal", coding="5-point Likert -> 0-4",
         fn=_ordinal("ChkBldSugPriBolus", _LIKERT_5)),
    dict(name="MissDosePerWeek", source="MissInsulinDoseFreq", block="D. Self-management",
         kind="ordinal", coding="6 frequency levels -> approx doses missed per week",
         fn=_ordinal("MissInsulinDoseFreq", _MISS_DOSE_PER_WEEK)),
    dict(name="PreMealBolus", source="MealBolusInj", block="D. Self-management", kind="binary",
         coding="6 levels -> bolus taken before the meal = 1, otherwise 0",
         fn=lambda df: pd.Series(
             np.where(df["MealBolusInj"].isna(), np.nan,
                      df["MealBolusInj"].isin(_PRE_MEAL_BOLUS).astype(float)),
             index=df.index, dtype=float)),
    dict(name="BedCorrHighBG", source="InsulinBedCorrHighBG", block="D. Self-management",
         kind="ordinal", coding="5-point Likert -> 0-4",
         fn=_ordinal("InsulinBedCorrHighBG", _LIKERT_5)),
    dict(name="BedtimeSnack", source="BedtimeSnack", block="D. Self-management", kind="binary",
         coding="Yes = 1", fn=_binary("BedtimeSnack", "Yes")),
    dict(name="n_bg_test_barriers", source="BGTestAff* (8)", block="D. Self-management",
         kind="count", coding="checkbox family -> count", fn=None),
    dict(name="n_sh_factors", source="SHFac* (13)", block="D. Self-management",
         kind="count", coding="checkbox family -> count", fn=None),
    dict(name="DaySnackBolusFreq", source="BolDaySnackFreq", block="D. Self-management",
         kind="ordinal", coding="5-point Likert -> 0-4; not-applicable -> NaN",
         fn=_ordinal("BolDaySnackFreq", _LIKERT_5),
         conditional="not applicable for patients with no regular snacks"),
    dict(name="BedSnackBolusFreq", source="BolusBedtimeSnackFreq", block="D. Self-management",
         kind="ordinal", coding="5-point Likert -> 0-4",
         fn=_ordinal("BolusBedtimeSnackFreq", _LIKERT_5),
         conditional="asked of bedtime snackers only"),

    # --- E. Lifestyle ---
    dict(name="ExerciseDaysPerWeek", source="DaysWkEx", block="E. Lifestyle", kind="numeric",
         coding="as-is (days/week)", fn=_passthrough("DaysWkEx")),
    dict(name="DrinkDaysPerMonth", source=("DaysWkDrinkAlc", "DaysWkDrinkAlcNone"),
         block="E. Lifestyle", kind="numeric",
         coding="as-is (days/month, see docstring); 0 where none ticked",
         fn=_drink_days_per_month),

    # --- F. Sensory / physical ---
    dict(name="WearCorrLens", source="WearCorrLens", block="F. Sensory/physical", kind="binary",
         coding="Yes = 1 (1 dont-know response grouped with No)",
         fn=_binary("WearCorrLens", "Yes")),
    dict(name="UseVisAid", source="UseVisAid", block="F. Sensory/physical", kind="binary",
         coding="Yes = 1 (1 dont-know response grouped with No)",
         fn=_binary("UseVisAid", "Yes")),
    dict(name="HeadInjLostCons", source="HeadInjLostCons", block="F. Sensory/physical", kind="binary",
         coding="Yes = 1 (4 dont-know responses grouped with No)",
         fn=_binary("HeadInjLostCons", "Yes")),
    dict(name="Pacemaker", source="Pacemaker", block="F. Sensory/physical", kind="binary",
         coding="Yes = 1", fn=_binary("Pacemaker", "Yes")),
]

# Source columns deliberately excluded, with the reason recorded in the
# coding table. Anything in BDemoLifeDiabHxMgmt not consumed by
# PREDICTOR_SPEC, a checkbox family, or this map is reported as
# "unclassified" so nothing can be dropped silently.
EXCLUDED = {
    "RecID": "record identifier, not a covariate",
    "PtID": "join key",
    "Race": "near-constant (191/201 White) -- not estimable, causes separation",
    "Ethnicity": "near-constant (194/201 not Hispanic/Latino)",
    "NativeEng": "near-constant (195/201 yes)",
    "AgeLearnEng": "n=6 observed",
    "GlucMonMethod": "near-constant (194/201 no difficulty)",
    "OralMedMethod": "near-constant (174/201 solely responsible, no difficulty)",
    "NumHospDKA": "9/200 nonzero -- too sparse to estimate at this n",
    "DaysMonBingeAlc": "n=9 observed",
    "MaritalStatus": "consumed by Partnered",
    "InsSingleService": "checkbox, 7/201 ticked",
    "InsNoCoverage": "checkbox, 3/201 ticked",
    "InsulinUsed1": "brand name, 11 levels, no principled collapse at this n",
    "InsulinUsed2": "brand name, n=81 observed",
    "InsulinUsed3": "n=1 observed",
    "InjUserPumpUsed": "asked of injectors only (n=83)",
    "InjUseMethod": "asked of injectors only (n=83), near-constant within them",
    "PumpUseMethod": "asked of pump users only (n=118), near-constant within them",
    "HeadInjOcc": "asked only of the 35 with a head injury; timing, not exposure",
}


# --------------------------------------------------------------------------
# Building the predictor frame
# --------------------------------------------------------------------------

_FLAG_SUFFIXES = ("Unk", "Unkown", "NoAns", "DNA", "None")


def _minority_count(s: pd.Series) -> int:
    """Size of the smallest level, for a binary or nominal column."""
    counts = s.value_counts(dropna=True)
    return int(counts.min()) if len(counts) else 0


def build_demographic_predictors(
    df_demo_life: pd.DataFrame,
    id_col: str = "PtID",
    min_minority: int = 10,
    min_obs_frac: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Turn the 127-column demographics table into a modellable predictor set.

    Applies :data:`PREDICTOR_SPEC` -- checkbox recoding, ordinal scoring,
    binary collapsing, checkbox-family counts -- then two data-driven
    guards that depend on the cohort actually present:

    min_minority
        A binary or nominal predictor whose smallest level holds fewer
        than this many patients is dropped. At n~190 a 1-in-20 cell
        produces a coefficient with a standard error large enough to be
        uninformative at best and a separation failure at worst. The
        default of 10 is roughly 5% of the cohort.
    min_obs_frac
        A predictor observed for less than this fraction of patients is
        moved to the *conditional* set rather than dropped. Median-imputing
        "how long have you used a pump" for a patient who does not use one
        invents data; those predictors are returned but flagged, so they
        can be reported separately from the main screen instead of being
        silently filled.

    Every one of the source columns is accounted for in the returned
    coding table -- kept, collapsed into a family count, or dropped with a
    stated reason -- so no column disappears without a record.

    Parameters
    ----------
    df_demo_life : DataFrame
        The raw BDemoLifeDiabHxMgmt table, one row per patient.
    id_col : str
        Patient key; becomes the index of both returned frames' alignment.
    min_minority, min_obs_frac
        See above.

    Returns
    -------
    predictors : DataFrame
        Indexed by id_col. Numeric predictors as floats, nominal ones left
        as text for downstream one-hot encoding. Carries two attrs:
        ``attrs["main"]`` (predictor names for the primary screen) and
        ``attrs["conditional"]`` (those defined only for a subgroup).
    coding_table : DataFrame
        One row per source column: "source_column", "predictor", "block",
        "kind", "coding", "n_obs", "pct_obs", "status", "reason".
    """
    df = df_demo_life.set_index(id_col)
    n = len(df)

    rows = []
    built = {}
    consumed = {id_col}
    main, conditional = [], []

    # --- checkbox families -> counts ---
    family_of = {}
    for name, spec in _CHECKBOX_FAMILIES.items():
        prefix = spec["prefix"].lower()
        skip = spec["skip_prefix"].lower() if spec["skip_prefix"] else None
        members = [
            c for c in df.columns
            if c.lower().startswith(prefix)
            and not (skip and c.lower().startswith(skip))
            and c not in spec["exclude"]
        ]
        built[name] = df[members].notna().sum(axis=1).astype(float)
        main.append(name)
        for c in members:
            consumed.add(c)
            family_of[c] = name
        for c in spec["exclude"]:
            if c in df.columns:
                consumed.add(c)
                rows.append(dict(
                    source_column=c, predictor=name, block=spec["block"], kind="count",
                    coding=f"none-of-these tick; excluded from the {name} sum",
                    n_obs=int(df[c].notna().sum()), status="collapsed",
                    reason="a none-of-these tick means the count is 0, not 1",
                ))
        for c in members:
            rows.append(dict(
                source_column=c, predictor=name, block=spec["block"], kind="count",
                coding=f"checkbox summed into {name}",
                n_obs=int(df[c].notna().sum()), status="collapsed",
                reason=f"{len(members)} sparse binaries collapsed to one count",
            ))

    # --- spec-driven predictors ---
    for spec in PREDICTOR_SPEC:
        name = spec["name"]
        sources = spec["source"] if isinstance(spec["source"], tuple) else (spec["source"],)
        if spec["fn"] is None:          # checkbox family, already built above
            fam_rows = [r for r in rows if r["predictor"] == name]
            n_obs = int(built[name].notna().sum())
            rows.append(dict(
                source_column=spec["source"], predictor=name, block=spec["block"],
                kind="count", coding=spec["coding"], n_obs=n_obs, status="kept",
                reason=f"{len(fam_rows)} source columns collapsed",
            ))
            continue

        values = spec["fn"](df)
        n_obs = int(values.notna().sum())
        obs_frac = n_obs / n
        is_categorical = spec["kind"] in ("binary", "nominal")

        status, reason = "kept", ""
        if values.nunique(dropna=True) < 2:
            status, reason = "dropped", "no variation after coding"
        elif is_categorical and _minority_count(values) < min_minority:
            status, reason = "dropped", (
                f"smallest level has {_minority_count(values)} patients "
                f"(< min_minority={min_minority})"
            )
        elif spec.get("conditional"):
            status, reason = "conditional", spec["conditional"]
        elif obs_frac < min_obs_frac:
            status, reason = "conditional", (
                f"observed for {obs_frac:.0%} of the cohort "
                f"(< min_obs_frac={min_obs_frac:.0%})"
            )

        if status == "kept":
            built[name] = values
            main.append(name)
        elif status == "conditional":
            built[name] = values
            conditional.append(name)

        for src in sources:
            consumed.add(src)
        rows.append(dict(
            source_column=" + ".join(sources), predictor=name, block=spec["block"],
            kind=spec["kind"], coding=spec["coding"], n_obs=n_obs,
            status=status, reason=reason,
        ))

    # --- everything not consumed: excluded, with a reason ---
    for c in df.columns:
        if c in consumed:
            continue
        if df[c].notna().sum() == 0:
            reason = "no observed values at all"
        elif c in EXCLUDED:
            reason = EXCLUDED[c]
        elif any(c.endswith(sfx) for sfx in _FLAG_SUFFIXES):
            reason = "companion skip/unknown flag for another column, not a covariate"
        else:
            reason = "unclassified -- not covered by PREDICTOR_SPEC or EXCLUDED"
        rows.append(dict(
            source_column=c, predictor=None, block=None, kind=None, coding=None,
            n_obs=int(df[c].notna().sum()), status="dropped", reason=reason,
        ))

    predictors = pd.DataFrame(built, index=df.index)
    predictors.attrs["main"] = main
    predictors.attrs["conditional"] = conditional

    coding_table = pd.DataFrame(rows)
    coding_table["pct_obs"] = 100 * coding_table["n_obs"] / n
    coding_table = coding_table[[
        "source_column", "predictor", "block", "kind", "coding",
        "n_obs", "pct_obs", "status", "reason",
    ]].sort_values(["status", "block", "predictor"], na_position="last")
    return predictors, coding_table


# --------------------------------------------------------------------------
# Fitting machinery
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Dataset 2's predictor set (tblAPtSummary)
# --------------------------------------------------------------------------

_DS2_EDU_YEARS = {"11": 11.0, "12": 12.0, "Associates": 14.0,
                  "Bachelors": 16.0, "Masters": 18.0, "Professional": 20.0}
_DS2_SEV_HYPO = {"0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, ">3": 4.0}

DS2_EXCLUDED = {
    "RecID": "record identifier, not a covariate",
    "RandDt": "randomization timestamp, not a patient characteristic",
    "Race": "425/451 White -- no estimable effect, causes separation",
    "Ethnicity": "416/451 Not Hispanic or Latino -- same",
    "Height": "folded into BMI",
    "Weight": "folded into BMI",
}


def build_demographic_predictors_ds2(df_demo: pd.DataFrame) -> tuple:
    """
    Dataset 2's 16-column `tblAPtSummary` into a modelling frame, with an
    audit trail.

    The same contract as :func:`build_demographic_predictors` -- a frame
    indexed by PtID plus a table saying what happened to every source column
    -- but a far smaller job. Dataset 1 needed a 200-line hand-written spec
    because `BDemoLifeDiabHxMgmt` has 127 columns with checkbox families,
    companion skip-flags and banded ordinal text. `tblAPtSummary` has 16
    tidy ones, so the whole spec fits here.

    Four decisions worth stating, because they are judgement rather than
    transcription:

    - **`AgeAsOfRandDt` is the patient's age now, not their age at
      diagnosis.** It is not the same variable as Dataset 1's `T1DDiagAge`
      and must not be read across as if it were. `DurDiabetes` is also
      present, so `AgeAtDiagnosis = Age - DurDiabetes` recovers the
      Dataset 1 quantity as a derived column. All three cannot go into one
      model -- the third is exactly the difference of the other two -- and
      the coding table flags that.
    - **Height and Weight are folded into BMI.** In a cohort whose median
      age is 18 they are mostly measuring growth, and separately they cost
      two degrees of freedom to say one thing.
    - **`TxGroup` is kept.** It is the trial arm, not a patient
      characteristic, so like Dataset 1's `InsulinInfoSource` it is a
      candidate for a *mechanical* association: patients randomized to
      real-time CGM see their own trace, which can plausibly change both
      how much sensor data they generate and what their glucose does. It
      earns a caveat rather than an interpretation if it turns up.
    - **`EduCareGvrP` is collapsed to a binary.** Its four levels are
      Subject / Mother / Father / Spouse with the last at n=4; whether the
      patient manages their own care is the information in it, and that
      costs one degree of freedom instead of three.

    Returns
    -------
    (predictors, coding_table). `predictors.attrs["main"]` lists the model
    columns, matching the Dataset 1 builder's interface so the same screen,
    quadratic and confirmatory functions consume either without changes.
    """
    df = df_demo.set_index("PtID")
    out, rows = {}, []

    def keep(name, source, block, kind, coding, series):
        out[name] = series
        rows.append(dict(predictor=name, source_column=source, block=block, kind=kind,
                         coding=coding, n_obs=int(series.notna().sum()),
                         status="kept", reason=None))

    keep("Gender", "Gender", "A. Demographic", "nominal", "as-is (F/M)", df["Gender"])
    keep("Age", "AgeAsOfRandDt", "A. Demographic", "numeric",
         "years, at randomization -- CURRENT age, not age at diagnosis",
         pd.to_numeric(df["AgeAsOfRandDt"], errors="coerce"))
    keep("DiabetesDuration", "DurDiabetes", "B. Diabetes history", "numeric",
         "years since diagnosis", pd.to_numeric(df["DurDiabetes"], errors="coerce"))
    keep("AgeAtDiagnosis", "AgeAsOfRandDt - DurDiabetes", "B. Diabetes history", "numeric",
         "DERIVED; exactly collinear with Age and DiabetesDuration -- never "
         "put all three in one model",
         pd.to_numeric(df["AgeAsOfRandDt"], errors="coerce")
         - pd.to_numeric(df["DurDiabetes"], errors="coerce"))
    keep("BMI", "Weight / Height^2", "A. Demographic", "numeric", "DERIVED, kg/m^2",
         pd.to_numeric(df["Weight"], errors="coerce")
         / (pd.to_numeric(df["Height"], errors="coerce") / 100.0) ** 2)
    keep("InsulinPump", "InsulinModality", "C. Treatment & device", "binary",
         "1 = Pump, 0 = Injections", (df["InsulinModality"] == "Pump").astype(float))
    keep("NumSevHypo", "NumSevHypo", "B. Diabetes history", "ordinal",
         "0/1/2/3/>3 -> 0,1,2,3,4", df["NumSevHypo"].map(_DS2_SEV_HYPO))
    keep("MeterChecksPerDay", "HGMReadAvg", "D. Self-management", "numeric",
         "home meter reads per day (64 patients missing)",
         pd.to_numeric(df["HGMReadAvg"], errors="coerce"))
    keep("SelfManagedCare", "EduCareGvrP", "D. Self-management", "binary",
         "1 = Subject is the educated caregiver, 0 = a parent or spouse is",
         (df["EduCareGvrP"] == "Subject").astype(float))
    keep("CaregiverEduYears", "EduCareGvrPEdu", "A. Demographic", "ordinal",
         "degree -> years of schooling", df["EduCareGvrPEdu"].map(_DS2_EDU_YEARS))
    keep("TxGroup", "TxGroup", "E. Study design", "binary",
         "1 = RT-CGM arm, 0 = Control -- trial arm, not a patient characteristic",
         (df["TxGroup"] == "RT-CGM").astype(float))

    for col, reason in DS2_EXCLUDED.items():
        if col in df_demo.columns:
            rows.append(dict(predictor=None, source_column=col, block=None, kind=None,
                             coding=None, n_obs=int(df_demo[col].notna().sum()),
                             status="dropped", reason=reason))

    predictors = pd.DataFrame(out)
    predictors.attrs["main"] = [c for c in predictors.columns]
    predictors.attrs["conditional"] = []
    coding_table = pd.DataFrame(rows)
    return predictors, coding_table


def build_hba1c_ds2(df_lab: pd.DataFrame, visit: str = "Randomization") -> pd.DataFrame:
    """
    One baseline HbA1c per patient from `tblALabHbA1c`.

    Dataset 2 measures HbA1c at five visits per patient across the trial.
    Only the randomization visit is used: the later ones are post-
    intervention, and in a trial where half the cohort was randomized to
    real-time CGM they are partly an outcome of the arm rather than a
    baseline characteristic. Falls back to a patient's earliest available
    result when the randomization visit is missing.
    """
    lab = df_lab[df_lab["LabA1cResult"].notna()].copy()
    baseline = lab[lab["Visit"] == visit].groupby("PtID")["LabA1cResult"].first()
    earliest = lab.sort_values("LabHbA1cDt").groupby("PtID")["LabA1cResult"].first()
    return baseline.reindex(earliest.index).fillna(earliest).to_frame("HBA1C")


def _build_design(frame: pd.DataFrame, cols: list) -> tuple[pd.DataFrame, dict]:
    """
    Median/mode-impute, one-hot encode, add an intercept.

    Returns the design matrix and a map from each requested predictor to
    the design columns it produced -- a nominal predictor spans several,
    and testing it means testing them jointly rather than one at a time.
    """
    sub = frame[cols].copy()
    numeric = sub.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in sub.columns if c not in numeric]

    for c in numeric:
        sub[c] = sub[c].fillna(sub[c].median())
    for c in categorical:
        mode = sub[c].mode(dropna=True)
        sub[c] = sub[c].fillna(mode.iloc[0] if len(mode) else "missing")

    X = pd.get_dummies(sub, columns=categorical, drop_first=True).astype(float)
    terms = {
        c: ([c] if c in numeric
            else [d for d in X.columns if d.startswith(f"{c}_")])
        for c in cols
    }
    X = sm.add_constant(X, has_constant="add")
    return X, terms


_FAMILIES = {"binomial": sm.families.Binomial, "gaussian": sm.families.Gaussian}


def _resolve_family(family):
    """
    "binomial" / "gaussian" (or a statsmodels family instance) -> instance.

    Binomial-with-logit is right for the missingness facets, which are
    proportions in [0, 1]. It is wrong for an unbounded target like mean
    glucose in mg/dL, which needs an identity link and no mean-variance
    constraint -- hence the switch rather than a second copy of every
    function. Under Gaussian, `scale="X2"` is the ordinary residual
    variance and the deviance-difference F test reduces to the classical
    F test for adding a term, so the rest of the machinery carries over
    unchanged.
    """
    if isinstance(family, str):
        try:
            return _FAMILIES[family.lower()]()
        except KeyError:
            raise ValueError(f"family must be one of {sorted(_FAMILIES)}, got {family!r}")
    return family


def _fit(y, X, scale, family="binomial"):
    return sm.GLM(y, X, family=_resolve_family(family)).fit(scale=scale)


def _is_logit(family) -> bool:
    """Whether exp(coef) is an odds ratio, i.e. whether that column means anything."""
    return isinstance(_resolve_family(family), sm.families.Binomial)


def _joint_test(res, design_cols, term_names, use_f):
    """Wald test that every coefficient in `term_names` is zero."""
    R = np.zeros((len(term_names), len(design_cols)))
    for i, t in enumerate(term_names):
        R[i, list(design_cols).index(t)] = 1.0
    try:
        w = res.wald_test(R, use_f=use_f, scalar=True)
    except TypeError:                        # older statsmodels: no `scalar`
        w = res.wald_test(R, use_f=use_f)
    return float(np.squeeze(w.statistic)), float(np.squeeze(w.pvalue))


def _add_fdr(df: pd.DataFrame, p_col: str, by: str = "target",
             alpha: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg within each `by` group; NaN p-values pass through."""
    df = df.copy()
    df["q_value"] = np.nan
    df["significant"] = False
    for _, idx in df.groupby(by).groups.items():
        block = df.loc[idx, p_col]
        ok = block.notna()
        if not ok.any():
            continue
        reject, q, _, _ = multipletests(block[ok].to_numpy(), alpha=alpha, method="fdr_bh")
        df.loc[block[ok].index, "q_value"] = q
        df.loc[block[ok].index, "significant"] = reject
    return df


# --------------------------------------------------------------------------
# Stage A: per-predictor screen
# --------------------------------------------------------------------------

def screen_predictors(
    df: pd.DataFrame,
    target_cols: list,
    predictor_cols: list,
    alpha: float = 0.05,
    scale="X2",
    family="binomial",
) -> pd.DataFrame:
    """
    One GLM per (target, predictor) pair, with FDR control across predictors.

    Fitting all ~30 predictors jointly on ~190 patients would be
    unidentified, so each is given its own model -- intercept plus that
    predictor alone -- and the resulting p-values are Benjamini-Hochberg
    corrected *within each target*. Correcting within rather than across
    targets keeps each facet's answer interpretable on its own: the three
    facets are three separate questions about the same cohort, not 90
    interchangeable tests.

    A nominal predictor contributes several design columns; it is judged
    by a joint Wald test on all of them at once rather than by whichever
    of its levels happened to look most extreme.

    A significant predictor here is evidence *against* MCAR for that
    facet: the amount of CGM data a patient is missing varies
    systematically with something observable about them.

    Parameters
    ----------
    df : DataFrame
        Contains target_cols and predictor_cols, one row per patient.
    target_cols : list of str
        Missingness facets, each already a proportion in [0, 1].
    predictor_cols : list of str
        Candidate predictors, screened one at a time.
    alpha : float
        FDR level for the BH correction.
    scale : {"X2", 1.0, ...}
        GLM dispersion. "X2" (default) estimates it from the Pearson
        chi-square -- quasi-binomial, appropriate for a continuous
        proportion. Pass 1.0 for textbook fixed-scale binomial.
    family : {"binomial", "gaussian"}
        Response family. "binomial" (default) suits proportion targets;
        "gaussian" suits unbounded ones such as mean glucose in mg/dL, and
        blanks the "odds_ratio" column, which only means something under a
        logit link.

    Returns
    -------
    DataFrame, one row per (target, predictor): "target", "predictor",
    "n_terms", "coef", "std_err", "odds_ratio", "var_explained", "stat",
    "p_value", "q_value", "significant", "dispersion", "note". "coef" and
    "odds_ratio" are NaN for multi-level predictors, where no single
    number summarises the effect.

    "var_explained" is the deviance ratio 1 - deviance/null_deviance --
    exactly R-squared under a Gaussian family, its deviance analogue
    otherwise. It is there to be read *next to* the q-value rather than
    after it: on 190-odd patients a predictor can be unambiguously
    non-null and still account for a percent or two of the spread, which
    is a different conclusion from the same q-value on a predictor that
    accounts for forty.
    """
    use_f = scale != 1.0
    report_or = _is_logit(family)
    rows = []
    for target in target_cols:
        y = df[target].astype(float)
        for predictor in predictor_cols:
            X, terms = _build_design(df, [predictor])
            names = terms[predictor]
            base = dict(target=target, predictor=predictor, n_terms=len(names),
                        coef=np.nan, std_err=np.nan, odds_ratio=np.nan,
                        var_explained=np.nan, stat=np.nan, p_value=np.nan,
                        dispersion=np.nan, note=None)
            if not names:
                rows.append({**base, "note": "no design columns after encoding"})
                continue
            try:
                res = _fit(y, X, scale, family)
                stat, p = _joint_test(res, X.columns, names, use_f)
            except Exception as exc:
                rows.append({**base, "note": f"fit failed: {exc}"})
                continue
            row = {**base, "stat": stat, "p_value": p, "dispersion": float(res.scale),
                   "var_explained": 1.0 - res.deviance / res.null_deviance}
            if len(names) == 1:
                row["coef"] = float(res.params[names[0]])
                row["std_err"] = float(res.bse[names[0]])
                if report_or:
                    row["odds_ratio"] = float(np.exp(row["coef"]))
            rows.append(row)

    out = _add_fdr(pd.DataFrame(rows), "p_value", by="target", alpha=alpha)
    return out.sort_values(["target", "p_value"], na_position="last").reset_index(drop=True)


# --------------------------------------------------------------------------
# The quadratic layer
# --------------------------------------------------------------------------

def quadratic_candidates(df: pd.DataFrame, predictor_cols: list,
                         min_unique: int = 6) -> list:
    """
    The predictors a quadratic term can actually be estimated on.

    Three conditions, all of them about support rather than about the
    variable's meaning:

    - numeric (a one-hot column has no scale to be quadratic in);
    - at least `min_unique` distinct observed values -- three is the bare
      algebraic minimum to identify a parabola, and six leaves enough
      spread that a fitted bend is not driven by one or two points;
    - a nonzero interquartile range. This is what excludes `CPEP`, which
      has 27 distinct values but sits at the assay floor for three
      patients in four, so its middle 50% is a single repeated number and
      any curvature would be fitted entirely from the tail.
    """
    out = []
    for c in predictor_cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if s.nunique() >= min_unique and (s.quantile(0.75) - s.quantile(0.25)) > 0:
            out.append(c)
    return out


def test_quadratic(
    df: pd.DataFrame,
    target_cols: list,
    predictor_cols: list,
    min_unique: int = 6,
    alpha: float = 0.05,
    scale="X2",
    family="binomial",
) -> pd.DataFrame:
    """
    Test each eligible predictor for curvature in its effect on missingness.

    The linear-in-logit term the screen fits is necessarily *monotone* in
    the predictor: missingness can only rise or only fall across its whole
    range. Adding a squared term lifts that restriction, so an effect that
    peaks or bottoms out in the middle -- middling insulin doses, middling
    testing frequency -- becomes representable. The predictor is centred
    before squaring, which leaves x and x-squared close to orthogonal and
    keeps the linear coefficient interpretable.

    The comparison is a deviance-difference **F** test, not the usual
    likelihood-ratio chi-square: with dispersion estimated rather than
    fixed at 1 the binomial likelihood is a quasi-likelihood, and the LR
    statistic is not calibrated against chi-square. Scaling the deviance
    difference by the full model's dispersion and referring it to
    F(1, df_resid) is the corresponding quasi-likelihood test. With
    ``scale=1.0`` the two coincide up to the F-vs-chi-square reference.

    **Read `vertex_in_range` before reading `p_value`.** A significant
    squared term whose fitted turning point lies outside the observed data
    is not a U-shape -- it is a monotone relationship that steepens or
    flattens, and describing it as a peak would be reading the parabola
    where no data constrains it.

    Parameters
    ----------
    df, target_cols, scale, alpha, family
        As in :func:`screen_predictors`.
    predictor_cols : list of str
        Filtered through :func:`quadratic_candidates` before testing.
    min_unique : int
        Distinct-value floor for eligibility.

    Returns
    -------
    DataFrame, one row per (target, predictor): "target", "predictor",
    "p_linear" (the linear term's own p-value in the linear-only model,
    for contrast), "coef_linear", "coef_quad", "f_stat", "p_value",
    "q_value", "significant", "curvature" (convex/concave), "vertex",
    "vertex_in_range", "x_min", "x_max", "dispersion", "note".
    """
    eligible = quadratic_candidates(df, predictor_cols, min_unique=min_unique)
    rows = []
    for target in target_cols:
        y = df[target].astype(float)
        for predictor in eligible:
            x = pd.to_numeric(df[predictor], errors="coerce")
            x = x.fillna(x.median())
            xc = x - x.mean()
            base = dict(target=target, predictor=predictor, p_linear=np.nan,
                        coef_linear=np.nan, coef_quad=np.nan, f_stat=np.nan,
                        p_value=np.nan, curvature=None, vertex=np.nan,
                        vertex_in_range=False, x_min=float(x.min()),
                        x_max=float(x.max()), dispersion=np.nan, note=None)

            X_lin = sm.add_constant(pd.DataFrame({predictor: xc}), has_constant="add")
            X_quad = X_lin.assign(**{f"{predictor}^2": xc ** 2})
            try:
                red = _fit(y, X_lin, scale, family)
                full = _fit(y, X_quad, scale, family)
            except Exception as exc:
                rows.append({**base, "note": f"fit failed: {exc}"})
                continue

            dispersion = float(full.scale)
            f_stat = (red.deviance - full.deviance) / dispersion
            p = float(stats.f.sf(f_stat, 1, full.df_resid))

            b1 = float(full.params[predictor])
            b2 = float(full.params[f"{predictor}^2"])
            vertex = x.mean() - b1 / (2 * b2) if b2 != 0 else np.nan
            rows.append({
                **base,
                "p_linear": float(red.pvalues[predictor]),
                "coef_linear": b1, "coef_quad": b2,
                "f_stat": float(f_stat), "p_value": p,
                "curvature": "convex (U)" if b2 > 0 else "concave (inverted U)",
                "vertex": float(vertex),
                "vertex_in_range": bool(x.min() <= vertex <= x.max()),
                "dispersion": dispersion,
            })

    out = _add_fdr(pd.DataFrame(rows), "p_value", by="target", alpha=alpha)
    return out.sort_values(["target", "p_value"], na_position="last").reset_index(drop=True)


# --------------------------------------------------------------------------
# Stage B: confirmatory multivariable fit
# --------------------------------------------------------------------------

def fit_multivariable(
    df: pd.DataFrame,
    target_cols: list,
    predictor_cols: list,
    quadratic_cols: list = None,
    alpha: float = 0.05,
    scale="X2",
    family="binomial",
) -> dict:
    """
    One model per target holding all surviving predictors simultaneously.

    The screen answers "does this predictor relate to missingness at all";
    this answers "does it still, once the others are accounted for". Two
    predictors that both survive the screen may be the same signal twice
    over -- `UnitsInsTotal` and `UnitsInsBasal` measure overlapping things
    -- and only a joint fit separates them, which is why the variance
    inflation factors are returned alongside the coefficients rather than
    left to be checked separately.

    Keep `predictor_cols` short. This is a confirmatory fit on ~190
    patients, not a second search.

    Parameters
    ----------
    df, target_cols, alpha, scale, family
        As in :func:`screen_predictors`.
    predictor_cols : list of str
        Survivors from the screen.
    quadratic_cols : list of str, optional
        Predictors that additionally get a centred squared term, normally
        those that survived :func:`test_quadratic`.

    Returns
    -------
    dict with "summary" (one row per target and design term, with
    "p_value" and a within-target BH "q_value"), "models" (fitted
    statsmodels results per target), and "vif" (variance inflation factor
    per design term; >5 is worth a look, >10 is collinear).
    """
    quadratic_cols = quadratic_cols or []
    X, terms = _build_design(df, predictor_cols)

    not_numeric = [c for c in quadratic_cols if c not in X.columns]
    if not_numeric:
        raise ValueError(
            f"quadratic_cols must be numeric predictors present in the design; "
            f"{not_numeric} are not. A one-hot encoded nominal predictor has no "
            f"scale to be quadratic in -- see quadratic_candidates()."
        )

    for c in quadratic_cols:
        xc = X[c] - X[c].mean()
        X[c] = xc
        X[f"{c}^2"] = xc ** 2

    report_or = _is_logit(family)
    rows, models = [], {}
    for target in target_cols:
        y = df[target].astype(float)
        try:
            res = _fit(y, X, scale, family)
        except Exception as exc:
            models[target] = None
            rows.append(dict(target=target, term=None, coef=np.nan, std_err=np.nan,
                             odds_ratio=np.nan, p_value=np.nan,
                             note=f"fit failed: {exc}"))
            continue
        models[target] = res
        for term in res.params.index:
            if term == "const":
                continue
            rows.append(dict(
                target=target, term=term, coef=float(res.params[term]),
                std_err=float(res.bse[term]),
                odds_ratio=float(np.exp(res.params[term])) if report_or else np.nan,
                p_value=float(res.pvalues[term]), note=None,
            ))

    summary = _add_fdr(pd.DataFrame(rows), "p_value", by="target", alpha=alpha)

    vif = pd.DataFrame({
        "term": X.columns,
        "vif": [variance_inflation_factor(X.to_numpy(), i) for i in range(X.shape[1])],
    })
    vif = vif[vif["term"] != "const"].sort_values("vif", ascending=False).reset_index(drop=True)

    return {"summary": summary, "models": models, "vif": vif}


def plot_partial_effect(
    df: pd.DataFrame,
    target: str,
    predictor: str,
    scale="X2",
    family="binomial",
    n_grid: int = 200,
    ax=None,
):
    """
    Fitted target against one predictor, linear and quadratic overlaid.

    The two curves on the same axes are the point of the figure: where
    they diverge is exactly what the squared term bought. The shaded band
    is the quadratic fit's 95% interval on the mean, and the vertical rule
    marks the fitted turning point -- drawn dashed and annotated when it
    falls outside the observed range, since a vertex the data does not
    reach is an extrapolation rather than a finding.
    """
    x_raw = pd.to_numeric(df[predictor], errors="coerce")
    x = x_raw.fillna(x_raw.median())
    y = df[target].astype(float)
    centre = x.mean()
    xc = x - centre

    X_lin = sm.add_constant(pd.DataFrame({predictor: xc}), has_constant="add")
    X_quad = X_lin.assign(**{f"{predictor}^2": xc ** 2})
    lin = _fit(y, X_lin, scale, family)
    quad = _fit(y, X_quad, scale, family)

    grid = np.linspace(x.min(), x.max(), n_grid)
    gc = grid - centre
    G_lin = sm.add_constant(pd.DataFrame({predictor: gc}), has_constant="add")
    G_quad = G_lin.assign(**{f"{predictor}^2": gc ** 2})

    pred_quad = quad.get_prediction(G_quad).summary_frame(alpha=0.05)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.2))

    ax.scatter(x, y, s=14, alpha=0.35, color="0.45", label="patients", zorder=1)
    ax.fill_between(grid, pred_quad["mean_ci_lower"], pred_quad["mean_ci_upper"],
                    alpha=0.18, color="tab:red", lw=0, zorder=2)
    ax.plot(grid, lin.predict(G_lin), color="tab:blue", lw=2,
            label="linear (monotone)", zorder=3)
    ax.plot(grid, pred_quad["mean"], color="tab:red", lw=2,
            label="+ quadratic", zorder=4)

    b2 = float(quad.params[f"{predictor}^2"])
    if b2 != 0:
        vertex = centre - float(quad.params[predictor]) / (2 * b2)
        inside = x.min() <= vertex <= x.max()
        if inside:
            ax.axvline(vertex, color="tab:red", ls=":", lw=1.4,
                       label=f"vertex = {vertex:.3g}")
        else:
            ax.annotate(f"vertex at {vertex:.3g}, outside observed range\n"
                        f"-- curve is monotone over the data",
                        xy=(0.5, 0.94), xycoords="axes fraction", ha="center",
                        va="top", fontsize=8, color="tab:red")

    ax.set_xlabel(predictor)
    ax.set_ylabel(target)
    ax.set_title(f"{target} vs {predictor}")
    ax.legend(fontsize=8, framealpha=0.9)
    return ax
