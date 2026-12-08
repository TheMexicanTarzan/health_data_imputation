"""Haar wavelet features, dropout episodes and missingness facets."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pywt
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning


def concatenate_days(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
    fill_gaps: bool = True,
) -> pd.DataFrame:
    """One row per participant with all days laid end to end."""
    value_cols = sorted(
        (c for c in df_dia_dia.columns if c.startswith(value_prefix)),
        key=lambda c: int(c[len(value_prefix):]),
    )

    series = {}
    for pt_id, group in df_dia_dia.groupby(id_col, sort=True):
        group = group[[day_col, *value_cols]].sort_values(day_col)

        if fill_gaps:
            if pd.api.types.is_numeric_dtype(group[day_col]):
                full_days = pd.RangeIndex(group[day_col].min(), group[day_col].max() + 1)
            else:
                # Date strings: one row per calendar day.
                group = group.assign(**{day_col: pd.to_datetime(group[day_col])})
                full_days = pd.date_range(group[day_col].min(), group[day_col].max(), freq="D")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
                group = (
                    group.set_index(day_col)
                    .reindex(full_days)
                    .rename_axis(day_col)
                    .reset_index()
                )

        series[pt_id] = group[value_cols].to_numpy().reshape(-1)

    max_len = max((len(s) for s in series.values()), default=0)
    width = max(4, len(str(max_len - 1)))
    columns = [f"t{i:0{width}d}" for i in range(max_len)]

    mat = np.full((len(series), max_len), np.nan)
    for i, s in enumerate(series.values()):
        mat[i, : len(s)] = s

    return pd.DataFrame(
        mat,
        index=pd.Index(series.keys(), name=id_col),
        columns=columns,
    )


def _find_valid_segments(
    series: np.ndarray,
    max_gap: int = 5,
) -> list[tuple[np.ndarray, int]]:
    """Split a 1-D array into contiguous segments at NaN runs > *max_gap*."""
    series = np.asarray(series, dtype=float)
    if series.ndim != 1:
        raise ValueError(
            "series must be 1-D — one patient's concatenated readings — but "
            f"got shape {series.shape}. Pass a whole concatenate_days() frame "
            "to segmented_dwt() instead, which handles all patients at once."
        )

    n = series.size
    if n == 0:
        return []

    isnan = np.isnan(series)
    if not isnan.any():
        return [(series.copy(), n)]

    # Locate every NaN run in one pass: the mask flips 0->1 at a run start and 1->0 one past its end.
    d = np.diff(np.concatenate(([0], isnan.view(np.int8), [0])))
    run_start = np.flatnonzero(d == 1)
    run_end = np.flatnonzero(d == -1)  # exclusive
    oversized = (run_end - run_start) > max_gap

    # Candidate spans are the stretches between consecutive oversized runs.
    lo = np.concatenate(([0], run_end[oversized]))
    hi = np.concatenate((run_start[oversized], [n]))

    segments: list[tuple[np.ndarray, int]] = []
    for a, b in zip(lo, hi):
        if b <= a:
            continue

        span_valid = ~isnan[a:b]
        if not span_valid.any():
            continue

        start = a + int(np.argmax(span_valid))
        end = b - int(np.argmax(span_valid[::-1]))  # exclusive

        seg = series[start:end].copy()
        seg_len = end - start

        # Linearly interpolate the small internal NaN gaps that remain
        nans = np.isnan(seg)
        if nans.any():
            x = np.arange(seg_len)
            seg[nans] = np.interp(x[nans], x[~nans], seg[~nans])

        segments.append((seg, seg_len))

    return segments


def _batched_wavedec(
    segments: list[np.ndarray],
    wavelet: str,
    level: int,
) -> list[list | None]:
    """Decompose many segments, transforming equal-length ones together."""
    results: list[list | None] = [None] * len(segments)

    by_len: dict[int, list[int]] = {}
    for k, seg in enumerate(segments):
        by_len.setdefault(seg.size, []).append(k)

    for seg_len, ks in by_len.items():
        actual_level = min(level, pywt.dwt_max_level(seg_len, wavelet))
        if actual_level < 1:
            continue

        if len(ks) == 1:
            results[ks[0]] = pywt.wavedec(segments[ks[0]], wavelet,
                                          level=actual_level)
            continue

        stacked = np.vstack([segments[k] for k in ks])
        coeffs_2d = pywt.wavedec(stacked, wavelet, level=actual_level, axis=-1)
        for j, k in enumerate(ks):
            results[k] = [c[j] for c in coeffs_2d]

    return results


def _as_rows(data) -> tuple[np.ndarray, list, bool]:
    """Normalise input to a 2-D (n_series, T) array."""
    if isinstance(data, pd.DataFrame):
        return data.to_numpy(dtype=float), list(data.index), True

    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        return arr[None, :], [0], False
    if arr.ndim == 2:
        return arr, list(range(arr.shape[0])), True

    raise ValueError(
        f"expected a 1-D series or a 2-D array/DataFrame, got shape {arr.shape}"
    )


_NO_DAYS = ((), np.empty((0, 0), dtype=float))


class _CurveMap(dict):
    """{curve label: segments}, remembering what the labels mean."""

    def __init__(self, mapping, index_names=None):
        super().__init__(mapping)
        self.index_names = index_names


def _day_blocks_by_patient(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
) -> dict:
    """Group a one-row-per-patient-day frame into per-patient day matrices."""
    for col in (id_col, day_col):
        if col not in df_dia_dia.columns:
            raise ValueError(
                f"df_dia_dia has no {col!r} column — expected a one-row-per-"
                f"patient-day frame with {id_col!r}, {day_col!r} and "
                f"{value_prefix}NNN measurement columns."
            )

    value_cols = sorted(
        (c for c in df_dia_dia.columns if c.startswith(value_prefix)),
        key=lambda c: int(c[len(value_prefix):]),
    )
    if not value_cols:
        raise ValueError(
            f"df_dia_dia has no {value_prefix}* measurement columns to "
            "decompose."
        )

    blocks = {}
    for pt_id, group in df_dia_dia.groupby(id_col, sort=True):
        group = group.sort_values(day_col)
        blocks[pt_id] = (
            list(group[day_col]),
            group[value_cols].to_numpy(dtype=float),
        )
    return blocks


def _per_day_curves(data, day_blocks: dict) -> tuple[list, list]:
    """Expand per-patient day blocks into one curve per patient-day."""
    if data is None:
        patients = list(day_blocks)
    elif isinstance(data, pd.DataFrame):
        patients = list(data.index)
    else:
        raise ValueError(
            "per_day=True identifies curves by (patient, day), so data must "
            "be a DataFrame indexed by patient (e.g. a concatenate_days() "
            "frame) or None to take every patient in df_dia_dia — got "
            f"{type(data).__name__}."
        )

    labels, units = [], []
    for pt_id in patients:
        days, block = day_blocks.get(pt_id, _NO_DAYS)
        for day, day_values in zip(days, block):
            labels.append((pt_id, day))
            units.append(day_values)

    return labels, units


def segmented_dwt(
    data,
    wavelet: str = "haar",
    level: int = 8,
    max_gap: int = 5,
    min_segment_len: int | None = None,
    df_dia_dia: pd.DataFrame | None = None,
    per_day: bool = False,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
):
    """Split gappy series at large NaN runs and run DWT on each segment."""
    if min_segment_len is None:
        min_segment_len = 2 ** level

    if per_day:
        if df_dia_dia is None:
            raise ValueError(
                "per_day=True needs the one-row-per-patient-day frame: pass "
                "df_dia_dia=... (the frame concatenate_days() was built from)."
            )
        day_blocks = _day_blocks_by_patient(df_dia_dia, id_col, day_col,
                                            value_prefix)
        labels, units = _per_day_curves(data, day_blocks)
        index_names, is_batch = [id_col, day_col], True
    else:
        units, labels, is_batch = _as_rows(data)
        index_names = None

    flat_segments: list[np.ndarray] = []
    owners: list[tuple[int, int]] = []  # (curve position, segment length)

    for i, unit in enumerate(units):
        for seg, seg_len in _find_valid_segments(unit, max_gap=max_gap):
            if seg_len < min_segment_len:
                continue
            flat_segments.append(seg)
            owners.append((i, seg_len))

    coeff_lists = _batched_wavedec(flat_segments, wavelet, level)

    per_curve: list[list[tuple[list, int]]] = [[] for _ in labels]
    for (i, seg_len), coeffs in zip(owners, coeff_lists):
        if coeffs is not None:
            per_curve[i].append((coeffs, seg_len))

    if not is_batch:
        return per_curve[0] or None

    return _CurveMap(
        {label: (segs or None) for label, segs in zip(labels, per_curve)},
        index_names=index_names,
    )


def pool_days_by_patient(segments_dwt: dict) -> dict:
    """Collapse a per-day segmented_dwt result to one curve per patient."""
    if not isinstance(segments_dwt, dict):
        raise ValueError(
            "pool_days_by_patient expects the cohort dict from "
            f"segmented_dwt(..., per_day=True), got {type(segments_dwt).__name__}."
        )

    pooled: dict = {}
    for label, segs in segments_dwt.items():
        if not (isinstance(label, tuple) and len(label) == 2):
            raise ValueError(
                "pool_days_by_patient expects (patient, day) keys — this map "
                f"is keyed by {label!r}. A per_day=False result is already "
                "one curve per patient and needs no pooling."
            )
        bucket = pooled.setdefault(label[0], [])
        if segs:
            bucket.extend(segs)

    names = getattr(segments_dwt, "index_names", None)
    return _CurveMap(
        {pt_id: (segs or None) for pt_id, segs in pooled.items()},
        index_names=names[:1] if names else None,
    )


def _logit_rc(rc):
    """Map relative energy contributions onto the log-odds scale."""
    return np.log(rc / (1 - rc + 1e-6))


def segmented_energy_contributions(
    segments_dwt: list[tuple[list, int]] | None,
    log: bool = False,
) -> np.ndarray | None:
    """Aggregate per-segment wavelet energy contributions by segment length."""
    if isinstance(segments_dwt, dict):
        matrix = _stack_patient_features(
            {label: segmented_energy_contributions(v)
             for label, v in segments_dwt.items()},
            fill=0.0,
            names=getattr(segments_dwt, "index_names", None),
        )
        return _logit_rc(matrix) if log else matrix

    if not segments_dwt:
        return None

    contributions: list[tuple[np.ndarray, int]] = []
    for coeffs, seg_len in segments_dwt:
        detail_coefs = coeffs[1:]  # exclude approximation coefficients
        if not detail_coefs:
            continue
        ac = np.array([np.sum(d ** 2) for d in detail_coefs])
        total = ac.sum()
        rc = ac / total if total > 0 else np.zeros_like(ac, dtype=float)
        contributions.append((rc, seg_len))

    if not contributions:
        return None

    target_levels = max(len(rc) for rc, _ in contributions)
    total_weight = sum(w for _, w in contributions)
    aggregated = np.zeros(target_levels, dtype=float)

    # Pad shorter RC vectors with 0 before averaging.
    for rc, weight in contributions:
        rc_padded = np.zeros(target_levels, dtype=float)
        rc_padded[target_levels - len(rc):] = rc
        aggregated += (weight / total_weight) * rc_padded

    return _logit_rc(aggregated) if log else aggregated


def segmented_mean_coefficient(
    segments_dwt: list[tuple[list, int]] | None,
) -> np.ndarray | None:
    """Length-weighted mean detail coefficient per level, across segments."""
    if isinstance(segments_dwt, dict):
        return _stack_patient_features(
            {label: segmented_mean_coefficient(v)
             for label, v in segments_dwt.items()},
            fill=np.nan,
            names=getattr(segments_dwt, "index_names", None),
        )

    if not segments_dwt:
        return None

    per_segment: list[tuple[np.ndarray, int]] = []
    for coeffs, seg_len in segments_dwt:
        detail_coefs = coeffs[1:]  # exclude approximation coefficients
        if not detail_coefs:
            continue
        mc = np.array([np.mean(d) for d in detail_coefs])
        per_segment.append((mc, seg_len))

    if not per_segment:
        return None

    target_levels = max(len(mc) for mc, _ in per_segment)
    weighted_sum = np.zeros(target_levels, dtype=float)
    level_weight = np.zeros(target_levels, dtype=float)

    for mc, weight in per_segment:
        offset = target_levels - len(mc)  # right-align on the finest level
        weighted_sum[offset:] += weight * mc
        level_weight[offset:] += weight

    return weighted_sum / level_weight


def _curve_index(labels: list, names: list | None) -> pd.Index:
    """Index for a feature matrix, flat or MultiIndex depending on the labels."""
    if labels and all(isinstance(k, tuple) for k in labels):
        return pd.MultiIndex.from_tuples(labels, names=names)
    return pd.Index(labels, name=names[0] if names else None)


def _stack_patient_features(
    per_patient: dict,
    fill: float,
    names: list | None = None,
) -> pd.DataFrame:
    """Assemble per-curve feature vectors into one right-aligned DataFrame."""
    labels = list(per_patient)
    index = _curve_index(labels, names)

    widths = [len(v) for v in per_patient.values() if v is not None]
    if not widths:
        return pd.DataFrame(index=index)

    n_levels = max(widths)
    columns = [f"cD_{j}" for j in range(n_levels, 0, -1)]

    mat = np.full((len(per_patient), n_levels), np.nan)
    for i, vec in enumerate(per_patient.values()):
        if vec is None:
            continue
        row = np.full(n_levels, fill, dtype=float)
        row[n_levels - len(vec):] = vec
        mat[i] = row

    return pd.DataFrame(mat, index=index, columns=columns)


def _missingness_facets(isnan: np.ndarray) -> tuple[float, float, float]:
    """Summarize one patient's NaN pattern as three [0, 1] facets."""
    n = isnan.size
    if n == 0:
        return np.nan, np.nan, np.nan
    if not isnan.any():
        return 0.0, 0.0, 0.0

    pct_missing = float(isnan.mean())

    change = np.flatnonzero(np.diff(isnan)) + 1
    run_starts = np.concatenate(([0], change))
    run_ends = np.concatenate((change, [n]))
    run_is_nan = isnan[run_starts]
    run_lengths = run_ends - run_starts

    nan_run_lengths = run_lengths[run_is_nan]
    total_nan = nan_run_lengths.sum()
    longest_nan_run = nan_run_lengths.max()

    longest_gap_frac = float(longest_nan_run / n)
    frag_frac = float(1 - longest_nan_run / total_nan)

    return pct_missing, longest_gap_frac, frag_frac


def compute_dia_missingness_features(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
) -> pd.DataFrame:
    """Per-patient CGM missingness profile, as three continuous [0, 1] facets."""
    concat = concatenate_days(
        df_dia_dia, id_col=id_col, day_col=day_col, value_prefix=value_prefix
    )

    n_steps = sum(1 for c in df_dia_dia.columns if c.startswith(value_prefix))

    if pd.api.types.is_numeric_dtype(df_dia_dia[day_col]):
        span_days = df_dia_dia.groupby(id_col)[day_col].agg(
            lambda s: s.max() - s.min() + 1
        )
    else:
        span_days = df_dia_dia.groupby(id_col)[day_col].agg(
            lambda s: (pd.to_datetime(s).max() - pd.to_datetime(s).min()).days + 1
        )
    true_length = span_days * n_steps

    facet_cols = ["pct_missing", "longest_gap_frac", "frag_frac"]
    records = [
        (pt_id, *_missingness_facets(row.to_numpy()[: true_length[pt_id]]))
        for pt_id, row in concat.isna().iterrows()
    ]
    return pd.DataFrame.from_records(
        records, columns=[id_col, *facet_cols]
    ).set_index(id_col)


def analyze_missingness_dependence(
    df: pd.DataFrame,
    target_cols: list[str],
    predictor_cols: list[str],
    alpha: float = 0.05,
    target_is_indicator: bool = False,
    scale=1.0,
) -> dict:
    """Test whether missingness in target_cols depends on predictor_cols."""
    predictors = df[predictor_cols].copy()

    empty_cols = [c for c in predictors.columns if predictors[c].isna().all()]
    if empty_cols:
        warnings.warn(
            f"analyze_missingness_dependence: dropping predictor(s) with no "
            f"observed values at all: {empty_cols}",
            stacklevel=2,
        )
        predictors = predictors.drop(columns=empty_cols)

    numeric_cols = predictors.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in predictors.columns if c not in numeric_cols]

    if numeric_cols:
        predictors[numeric_cols] = SimpleImputer(strategy="median").fit_transform(
            predictors[numeric_cols]
        )
    if categorical_cols:
        predictors[categorical_cols] = SimpleImputer(
            strategy="most_frequent"
        ).fit_transform(predictors[categorical_cols])

    X = pd.get_dummies(predictors, columns=categorical_cols, drop_first=True)
    X = sm.add_constant(X.astype(float), has_constant="add")

    def _skip_row(target_col, y, note):
        return {
            "target": target_col, "predictor": np.nan, "coef": np.nan,
            "std_err": np.nan, "z": np.nan, "p_value": np.nan,
            "odds_ratio": np.nan, "significant": False,
            "n_obs": len(y), "n_missing": int(y.sum()),
            "pct_missing": 100 * y.mean(), "note": note,
        }

    summary_rows = []
    models = {}

    for target_col in target_cols:
        if target_is_indicator:
            y = df[target_col].astype(float)
        else:
            y = df[target_col].isna().astype(int)

        if y.nunique() < 2:
            if target_is_indicator:
                note = f"no variation (constant value {y.iloc[0]:.4g})"
            else:
                note = "always missing" if y.iloc[0] == 1 else "never missing"
            summary_rows.append(_skip_row(target_col, y, note))
            models[target_col] = None
            continue

        try:
            if target_is_indicator:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", category=PerfectSeparationWarning)
                    model = sm.GLM(y, X, family=sm.families.Binomial()).fit(scale=scale)
            else:
                model = sm.Logit(y, X).fit(disp=False)
        except Exception as exc:
            summary_rows.append(_skip_row(target_col, y, f"fit failed: {exc}"))
            models[target_col] = None
            continue

        models[target_col] = model
        for predictor in model.params.index:
            if predictor == "const":
                continue
            coef = model.params[predictor]
            p_value = model.pvalues[predictor]
            summary_rows.append({
                "target": target_col,
                "predictor": predictor,
                "coef": coef,
                "std_err": model.bse[predictor],
                "z": model.tvalues[predictor],
                "p_value": p_value,
                "odds_ratio": np.exp(coef),
                "significant": bool(p_value < alpha),
                "n_obs": int(model.nobs),
                "n_missing": int(y.sum()),
                "pct_missing": 100 * y.mean(),
                "note": None,
            })

    return {"summary": pd.DataFrame(summary_rows), "models": models}


# Duration bands in minutes, as (upper_bound_inclusive, label).
GAP_BANDS = [
    (5, "5 min"),
    (15, "10-15 min"),
    (60, "20-60 min"),
    (180, "1-3 h"),
    (360, "3-6 h"),
    (1440, "6-24 h"),
    (np.inf, ">24 h"),
]


def gap_length_distribution(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
) -> pd.DataFrame:
    """Distribution of real CGM dropout lengths across the cohort."""
    concat = concatenate_days(
        df_dia_dia, id_col=id_col, day_col=day_col, value_prefix=value_prefix
    )
    n_steps = sum(1 for c in df_dia_dia.columns if c.startswith(value_prefix))
    minutes_per_step = 1440 / n_steps

    if pd.api.types.is_numeric_dtype(df_dia_dia[day_col]):
        span_days = df_dia_dia.groupby(id_col)[day_col].agg(
            lambda s: s.max() - s.min() + 1
        )
    else:
        span_days = df_dia_dia.groupby(id_col)[day_col].agg(
            lambda s: (pd.to_datetime(s).max() - pd.to_datetime(s).min()).days + 1
        )
    true_length = span_days * n_steps

    lengths = []
    for pt_id, row in concat.isna().iterrows():
        isnan = row.to_numpy()[: true_length[pt_id]]
        if not isnan.any():
            continue
        change = np.flatnonzero(np.diff(isnan)) + 1
        run_starts = np.concatenate(([0], change))
        run_ends = np.concatenate((change, [isnan.size]))
        lengths.extend((run_ends - run_starts)[isnan[run_starts]].tolist())

    lengths = np.array(lengths, dtype=int)
    minutes = lengths * minutes_per_step

    rows, lower = [], 0.0
    for upper, label in GAP_BANDS:
        sel = lengths[(minutes > lower) & (minutes <= upper)]
        rows.append({
            "band": label,
            "n_gaps": len(sel),
            "pct_gaps": 100 * len(sel) / len(lengths) if len(lengths) else np.nan,
            "missing_steps": int(sel.sum()),
            "pct_missing_time": 100 * sel.sum() / lengths.sum() if lengths.sum() else np.nan,
            "hours": sel.sum() * minutes_per_step / 60,
        })
        lower = upper

    out = pd.DataFrame(rows)
    out.attrs["lengths"] = lengths
    out.attrs["minutes_per_step"] = minutes_per_step
    return out
