import os
import warnings

import numpy as np
import pandas as pd
import pywt
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
import umap



def concatenate_days(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
    fill_gaps: bool = True,
) -> pd.DataFrame:
    """
    Reshape a one-row-per-patient-day CGM table into one row per patient,
    with that patient's full concatenated time series laid out across the
    columns.

    df_dia_dia has one row per (patient, day) with intraday measurements
    spread across columns named f"{value_prefix}{i:03d}" (e.g. CGM_001 ..
    CGM_288). This lays each patient's days end-to-end (ordered by day)
    into a single row, so a patient with 15 days ends up with 15 * 288
    time-step columns.

    Some patients have non-consecutive "dia" values (e.g. day 5 followed by
    day 7, skipping day 6 entirely). When fill_gaps is True (default), the
    missing days are inserted as fully-NaN stretches so each patient's row
    keeps a uniform 5-minute grid — otherwise the two surrounding days would
    be spliced together as if they were adjacent, hiding a real time gap.

    day_col may hold either a small integer day-index (dataset 1) or a
    calendar date string/Timestamp (dataset 2) — gap-filling switches
    between an integer RangeIndex and a daily date_range accordingly.

    Patients cover different day ranges (7 to 23 days in this dataset), so
    rows have different natural lengths; shorter rows are padded with NaN
    at the end to fit the widest patient.

    Parameters
    ----------
    df_dia_dia : DataFrame
        One row per patient-day. Must contain id_col, day_col, and the
        intraday measurement columns named f"{value_prefix}{i:03d}".
    id_col : str
        Column identifying the patient (default "PtID").
    day_col : str
        Column identifying the day index within a patient (default "dia").
    value_prefix : str
        Prefix of the intraday measurement columns (default "CGM_").
    fill_gaps : bool
        If True, insert NaN-filled stretches for any missing days within
        each patient's [min(day), max(day)] range (default True).

    Returns
    -------
    DataFrame indexed by id_col (name preserved), one row per patient, with
    one column per time step of the concatenated series (named "t0000",
    "t0001", ... in chronological order). Patients shorter than the longest
    series are NaN-padded at the end.
    """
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
                # Non-numeric day_col (e.g. "2000-08-07" date strings): treat
                # each row as a calendar day and fill gaps on a daily grid.
                group = group.assign(**{day_col: pd.to_datetime(group[day_col])})
                full_days = pd.date_range(group[day_col].min(), group[day_col].max(), freq="D")
            # reindex() over this many columns trips pandas' block-fragmentation
            # heuristic on the subsequent reset_index(); harmless here, so silence it.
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


# ---------------------------------------------------------------------------
# Segment-aware DWT pipeline
# ---------------------------------------------------------------------------

def _find_valid_segments(
    series: np.ndarray,
    max_gap: int = 5,
) -> list[tuple[np.ndarray, int]]:
    """
    Split a 1-D array into contiguous segments at NaN runs > *max_gap*.

    Within each segment, remaining small NaN gaps (≤ max_gap consecutive)
    are linearly interpolated so the returned segments are fully clean
    and ready for DWT.

    Parameters
    ----------
    series : ndarray or Series, shape (T,)
        *One* patient's concatenated time series (may contain NaN).
    max_gap : int
        Maximum consecutive NaN run allowed *inside* a segment.
        Runs longer than this trigger a split (default 5).

    Returns
    -------
    list of (clean_segment, segment_length) tuples.
        clean_segment : ndarray — NaN-free copy of the segment.
        segment_length : int — total length of the segment range
            (including interpolated small gaps), used as the weight
            for downstream aggregation.
    """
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

    # Locate every NaN run in one pass: the mask flips 0->1 at a run start
    # and 1->0 one past its end.
    d = np.diff(np.concatenate(([0], isnan.view(np.int8), [0])))
    run_start = np.flatnonzero(d == 1)
    run_end = np.flatnonzero(d == -1)  # exclusive
    oversized = (run_end - run_start) > max_gap

    # Candidate spans are the stretches between consecutive oversized runs.
    # Every NaN run left inside a span is <= max_gap by construction, so the
    # span only needs its leading/trailing NaNs trimmed before interpolation.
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
    """
    Decompose many segments, transforming equal-length ones together.

    ``pywt.wavedec`` is vectorised over a leading axis, so segments that share
    a length can be stacked and transformed in a single call.  Concatenated
    CGM records segment mostly on day boundaries, which makes those groups
    large in practice.

    Returns one coefficient list per input segment, in the input order.
    Entries are None where the segment was too short to decompose at all.
    """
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
    """
    Normalise input to a 2-D (n_series, T) array.

    Returns ``(rows, labels, is_batch)``.  A 1-D input becomes a single row
    with ``is_batch=False``, so callers can unwrap the result back to the
    single-series contract.
    """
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
    """
    ``{curve label: segments}``, remembering what the labels mean.

    A plain dict in every respect the aggregators care about — they keep
    testing ``isinstance(x, dict)`` — but it carries the names of the index
    levels its labels form, so a per-day result can build a properly named
    ``(PtID, dia)`` MultiIndex downstream instead of an anonymous one.
    """

    def __init__(self, mapping, index_names=None):
        super().__init__(mapping)
        self.index_names = index_names


def _day_blocks_by_patient(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    day_col: str = "dia",
    value_prefix: str = "CGM_",
) -> dict:
    """
    Group a one-row-per-patient-day frame into per-patient day matrices.

    The per-day counterpart of :func:`concatenate_days`: instead of laying a
    patient's days end-to-end into one long row, it stacks them into a
    (n_days, n_slots) block whose rows stay independent.  Missing days are
    simply absent rather than NaN-filled — nothing is spliced across them, so
    there is no gap to represent.

    Days are ordered by *day_col*, which sorts chronologically for both the
    integer day-index of dataset 1 and the ISO date strings of dataset 2.

    Returns
    -------
    dict mapping patient id -> ``(day_labels, block)``, where day_labels is
    that patient's *day_col* values in chronological order and block is the
    matching ndarray of shape (n_days, n_slots).
    """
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
    """
    Expand per-patient day blocks into one curve per patient-day.

    Which patients are covered, and in what order, comes from *data* when it
    is a ``concatenate_days()`` frame — so a per-day run and an aggregate run
    walk the cohort identically — or from df_dia_dia when *data* is None.
    Within a patient the days follow their chronological order.

    Returns ``(labels, units)``: the ``(patient, day)`` keys and the matching
    1-D day arrays.  A patient with no rows in df_dia_dia contributes no
    curves at all, since a per-day analysis has nothing to index for a day
    that was never recorded.
    """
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
    """
    Split gappy series at large NaN runs and run DWT on each segment.

    Segments each series at NaN runs longer than *max_gap* (small gaps inside
    a segment are linearly interpolated), discards segments too short to
    decompose, and applies ``pywt.wavedec`` to each survivor independently.

    Decomposing segments separately avoids injecting artificial low-frequency
    content, which is what happens when a single interpolation is stretched
    across a very large gap (e.g. a multi-day CGM sensor dropout).

    Accepts one patient or a whole cohort.  A ``concatenate_days()`` frame can
    be passed directly — every patient is segmented and transformed in one
    call, with equal-length segments batched into shared ``wavedec`` calls, so
    there is no need to loop over rows.

    Two modes are available, and they differ in *what one curve is* — which
    sets the unit of analysis for everything downstream:

    - ``per_day=False`` (default) — the *aggregate* transform.  One curve per
      patient: their concatenated recording, segmented only where an oversized
      gap forces it, so a segment may span many days and the coarse levels
      describe circadian and multi-day structure.
    - ``per_day=True`` — the *per-day* transform.  One curve per
      ``(patient, day)`` of *df_dia_dia*, each segmented and decomposed on its
      own.  No segment crosses midnight, every level describes within-day
      structure, and a day is 288 five-minute slots — which caps the usable
      depth well below the concatenated record's, making ``level=5`` the
      per-day counterpart of ``level=8`` on the concatenation.  Downstream
      feature matrices then carry one row per patient-day, on a
      ``(id_col, day_col)`` MultiIndex, so clustering and projections treat
      individual days as the observations.

    Use :func:`pool_days_by_patient` to collapse a per-day result back to one
    curve per patient — for the analyses that join on patient id, such as the
    demographic tests — without recomputing any transform.

    Parameters
    ----------
    data : ndarray, Series, DataFrame, or None
        Either one patient's concatenated series, shape (T,), or a cohort of
        them, shape (n_patients, T) — e.g. the output of
        :func:`concatenate_days`.  May contain NaN.  When ``per_day=True``
        the *values* come from df_dia_dia instead and this argument only
        fixes which patients are covered and in what order, so it must then
        be a patient-indexed DataFrame, or None meaning "every patient in
        df_dia_dia".
    wavelet : str
        Wavelet family passed to pywt (default "haar").
    level : int
        Requested DWT decomposition depth (default 8).  Segments too short
        for this depth are decomposed as deeply as they allow.
    max_gap : int
        Maximum consecutive NaN run allowed inside a segment.
        Gaps longer than this trigger a split (default 5).
    min_segment_len : int or None
        Minimum segment length to keep for DWT.  Segments shorter than
        this are discarded.  Defaults to ``2 ** level`` when None.
    df_dia_dia : DataFrame or None
        The one-row-per-patient-day source frame, required when
        ``per_day=True`` and ignored otherwise.  Must carry *id_col*,
        *day_col* and the ``f"{value_prefix}{i:03d}"`` measurement columns —
        i.e. the same frame :func:`concatenate_days` was built from.
    per_day : bool
        Make each patient-day its own curve instead of each patient
        (default False).  See the mode description above.
    id_col, day_col, value_prefix : str
        Column names in df_dia_dia, matching :func:`concatenate_days`
        (defaults "PtID", "dia", "CGM_").  Unused when ``per_day=False``.

    Returns
    -------
    For 1-D input: a list of (coeffs, segment_length) tuples, or None if no
    segment survived.

        coeffs : that segment's ``pywt.wavedec`` output,
            [cA_j, cD_j, ..., cD_1].  Note *j* varies between segments when
            they differ enough in length.
        segment_length : int — temporal span of the segment (including any
            interpolated small gaps), the weight for downstream aggregation.

    For 2-D input: a dict mapping each row label (the DataFrame index, or the
    positional index for a plain array) to that patient's list, or to None
    where the patient had no segment long enough.  Segments stay in
    chronological order within each patient.

    ``per_day=True`` always returns the cohort dict, keyed by ``(patient,
    day)`` tuples rather than by patient.  A day usually holds one segment,
    but splits into several when an oversized gap falls inside it, and maps
    to None when nothing in it reached *min_segment_len*.  Days a patient
    never recorded are absent rather than None — a per-day analysis has no
    row to index for them.
    """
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

    # Collect every segment across every curve, remembering its owner, so the
    # whole cohort can go through one batched transform.  All per_day changes
    # here is how many curves there are and how long each one is: a single day
    # rather than a whole concatenated record.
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
    """
    Collapse a per-day :func:`segmented_dwt` result to one curve per patient.

    Takes the ``{(patient, day): segments}`` map returned by
    ``segmented_dwt(..., per_day=True)`` and concatenates each patient's days
    into a single segment list, so the aggregators produce one row per patient
    again — what the analyses that join on patient id (the demographic tests,
    the group projections, GMM routing) need, while Sections that cluster days
    keep using the per-day map.

    This re-buckets the segments that were already computed; no transform is
    recomputed.  Because :func:`segmented_energy_contributions` and
    :func:`segmented_mean_coefficient` weight segments by length, pooling here
    gives each patient the length-weighted mean over their own days — a day
    with twice the observed data counts twice, exactly as a longer segment
    does inside the aggregate transform.

    Note the pooled curve is still *not* the aggregate (``per_day=False``)
    transform: its segments never cross midnight, so the coarse levels a
    multi-day segment would have resolved are simply not there.

    Parameters
    ----------
    segments_dwt : dict
        A per-day cohort map, keyed by ``(patient, day)``.

    Returns
    -------
    dict mapping patient -> that patient's segments across all their days, in
    chronological order, or None when no day of theirs was decomposable.
    """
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
    """
    Map relative energy contributions onto the log-odds scale.

    Matches the transform applied in :func:`wavelet_energy_contributions`.
    The 1e-6 in the denominator keeps RC_j = 1 finite; RC_j = 0 still maps to
    -inf, so callers enabling this on data that can hit exact zeros (a flat
    segment, or a coarse level no segment resolved) should expect -inf.
    """
    return np.log(rc / (1 - rc + 1e-6))


def segmented_energy_contributions(
    segments_dwt: list[tuple[list, int]] | None,
    log: bool = False,
) -> np.ndarray | None:
    """
    Aggregate per-segment wavelet energy contributions by segment length.

    Consumes the output of :func:`segmented_dwt`.  Computes RC_j = AC_j /
    sum_j(AC_j) with AC_j = ||d_j||^2 for each segment (approximation
    coefficients excluded, as in :func:`wavelet_energy_contributions`), then
    combines them into one vector via a mean weighted by segment length:

        RC_aggregated = sum_i (L_i / L_total) * RC_i

    so longer segments — which capture more representative frequency
    behaviour — carry proportionally more influence.

    Parameters
    ----------
    segments_dwt : list of (coeffs, segment_length), dict, or None
        Per-segment decompositions from :func:`segmented_dwt`.  Passing None
        (or an empty list) returns None, so the two calls chain directly.
        Passing the dict returned for a whole cohort aggregates every curve
        and returns a feature matrix — one row per patient from an aggregate
        run, one row per patient-day from a ``per_day=True`` run.
    log : bool
        When True, return log(RC / (1 - RC + 1e-6)) instead of RC — the
        log-odds transform used by :func:`wavelet_energy_contributions`, which
        spreads out the small high-frequency contributions that otherwise sit
        bunched near zero.  Applied *after* aggregation, so the weighted mean
        is still taken on the simplex where the length weights are defined;
        transforming each segment first would make the result depend on the
        segmentation in a way the RC_aggregated formula above does not
        describe.  Note an exact RC of 0 maps to -inf (see Notes).

    Returns
    -------
    For a single patient: ndarray, shape (n_levels,) — the length-weighted RC
    vector, ordered coarsest-to-finest like ``pywt.wavedec`` details
    ([cD_J, ..., cD_1]), or its log-odds when *log* is True.  None when there
    is nothing to aggregate.

    For a cohort dict: DataFrame indexed by curve — by patient, or by a
    ``(PtID, dia)`` MultiIndex when the dict came from ``per_day=True`` — with
    one column per detail level, named "cD_J" ... "cD_1" and right-aligned so
    a column always means the same scale.  Patients with no usable segment appear as all-NaN rows;
    patients that resolved fewer levels than the widest get 0 in the coarse
    columns they never reached (consistent with the per-segment convention
    below — an unresolved scale genuinely holds none of that patient's energy,
    so rows still sum to 1).

    Notes
    -----
    ``n_levels`` is the deepest decomposition any single segment supported,
    which may be below the requested depth when every segment is short.  With
    ``level`` and ``min_segment_len`` at their defaults and the Haar basis
    every kept segment supports the full depth, so ragged widths only arise
    for longer-filter wavelets such as db4.

    ``log=True`` maps an exact RC of 0 to -inf.  Two situations produce one:
    a segment with no detail energy at all (a perfectly flat stretch), and —
    in the cohort matrix — a coarse level the patient never resolved, which is
    zero-filled.  Neither occurs with the Haar defaults, but if either can in
    your configuration, check with ``np.isfinite`` before clustering.
    """
    if isinstance(segments_dwt, dict):
        # Aggregate and zero-fill in RC space, where the fill value is
        # meaningful, then transform the finished matrix in one pass.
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
    #
    # wavedec returns details coarsest-first ([cD_J, ..., cD_1]), so a segment
    # that only supports J' < J levels must be aligned at its *right* edge:
    # cD_1 always means the same physical frequency band (one sample period),
    # whereas its coarsest level cD_J' is a finer scale than the long segments'
    # cD_J. Padding on the left says "this segment carries no energy at the
    # coarse scales it was too short to resolve", which is the intended
    # semantics; padding on the right would average different scales together.
    for rc, weight in contributions:
        rc_padded = np.zeros(target_levels, dtype=float)
        rc_padded[target_levels - len(rc):] = rc
        aggregated += (weight / total_weight) * rc_padded

    return _logit_rc(aggregated) if log else aggregated


def segmented_mean_coefficient(
    segments_dwt: list[tuple[list, int]] | None,
) -> np.ndarray | None:
    """
    Length-weighted mean detail coefficient per level, across segments.

    The segmented counterpart of :func:`mean_coefficient`.  Computes
    mean(d_j) for every detail level of every segment (approximation
    coefficients excluded), then combines the segments into a single vector
    weighted by segment length:

        MC_aggregated[j] = sum_i (L_i * mean(d_j^i)) / sum_i L_i

    Parameters
    ----------
    segments_dwt : list of (coeffs, segment_length), dict, or None
        Per-segment decompositions from :func:`segmented_dwt`.  Passing None
        (or an empty list) returns None, so the two calls chain directly.
        Passing the dict returned for a whole cohort aggregates every curve
        and returns a feature matrix — one row per patient from an aggregate
        run, one row per patient-day from a ``per_day=True`` run.

    Returns
    -------
    For a single patient: ndarray, shape (n_levels,) — the length-weighted
    mean coefficient of each detail level, ordered coarsest-to-finest like
    ``pywt.wavedec`` details ([cD_J, ..., cD_1]).  None when there is nothing
    to aggregate.

    For a cohort dict: DataFrame indexed by curve (by patient, or by a
    ``(PtID, dia)`` MultiIndex for a ``per_day=True`` dict), columns
    "cD_J" ... "cD_1" right-aligned so a column always means the same scale.  Unlike the energy
    matrix, levels a patient never resolved are left NaN rather than 0 — for
    the same reason the per-level weights are renormalised below.

    Notes
    -----
    As in :func:`segmented_energy_contributions`, segments are right-aligned
    so that cD_1 (one sample period) lines up across segments of different
    lengths.

    Unlike that function, levels a segment was too short to resolve are
    treated as *missing* rather than as zero: the weights are renormalised per
    level, so each entry averages only the segments that actually reached that
    scale.  Zero-filling is correct for an energy share (a scale that was
    never resolved genuinely carries none of the segment's energy) but not for
    a mean — it would shrink the coarse levels toward zero in proportion to
    how fragmented the patient's record is, making the feature encode data
    availability rather than curve shape.  With the Haar basis and
    ``min_segment_len`` at its default every kept segment resolves every
    level, so the distinction only bites for longer-filter wavelets.
    """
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

    # The longest segment defines target_levels and so covers every entry,
    # and segment lengths are >= 1, hence level_weight is strictly positive.
    return weighted_sum / level_weight


def _curve_index(labels: list, names: list | None) -> pd.Index:
    """
    Index for a feature matrix, flat or MultiIndex depending on the labels.

    Per-patient results are keyed by a bare patient id and get a flat Index;
    per-day results are keyed by ``(patient, day)`` and get the matching
    two-level MultiIndex, so downstream code can group or join on either
    level by name.
    """
    if labels and all(isinstance(k, tuple) for k in labels):
        return pd.MultiIndex.from_tuples(labels, names=names)
    return pd.Index(labels, name=names[0] if names else None)


def _stack_patient_features(
    per_patient: dict,
    fill: float,
    names: list | None = None,
) -> pd.DataFrame:
    """
    Assemble per-curve feature vectors into one right-aligned DataFrame.

    Curves can resolve different numbers of detail levels, so vectors are
    right-aligned on cD_1 — the same reasoning as within a patient: cD_1 is
    one sample period for everyone, while the coarsest level a short record
    reached is a finer scale than a long record's.  Columns are therefore
    named for the scale they hold, and the levels a curve never reached are
    set to *fill*.

    Curves with no usable segment at all (value None) become all-NaN rows,
    which is distinct from *fill*: they resolved nothing, rather than having
    resolved a scale and found no content there.

    *names* labels the index levels, and comes from the ``index_names`` the
    cohort map carries: None for a per-patient map, ``[id_col, day_col]`` for
    a per-day one.
    """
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


def wavelet_energy_contributions(curves_dwt):
    """
    Compute the relative energy contribution of each wavelet detail level.

    AC_j = ||d_j||^2
    RC_j = AC_j / sum_j(AC_j)

    The approximation coefficients (index 0 in each wavedec output) are excluded,
    making the result invariant to vertical shifts.

    Parameters
    ----------
    curves_dwt : dict
        Maps class names to lists of pywt.wavedec outputs.
        Each decomposition: [cA_J, cD_J, cD_{J-1}, ..., cD_1].

    Returns
    -------
    dict
        Same keys as curves_dwt. Values are arrays of shape (n_curves, J)
        where J is the number of detail levels. Each row sums to 1.
    """
    result = {}
    for cls, decompositions in curves_dwt.items():
        contributions = []
        for coefs in decompositions:
            detail_coefs = coefs[1:]  # exclude approximation coefficients
            ac = np.array([np.sum(d ** 2) for d in detail_coefs])
            total = ac.sum()
            rc = ac / total if total > 0 else np.zeros_like(ac, dtype=float)
            # contributions.append(rc)
            contributions.append(np.log(rc/(1-rc+1e-6)))
        result[cls] = np.array(contributions)
    return result


def mean_coefficient(curves_dwt):
    """
    Compute the mean coefficient of each wavelet detail level.
    """
    result = {}
    for cls, decompositions in curves_dwt.items():
        contributions = []
        for coefs in decompositions:
            detail_coefs = coefs[1:]  # exclude approximation coefficients
            ac = np.array([np.mean(d) for d in detail_coefs])
            contributions.append(ac)
        result[cls] = np.array(contributions)
    return result


# ---------------------------------------------------------------------------
# Demographic grouping
# ---------------------------------------------------------------------------

_DEMO_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "BDemoLifeDiabHxMgmt.txt"
)

# Age-at-T1D-diagnosis bands. Boundaries track distinct physiological /
# behavioural regimes expected to leave a mark on DWT fluctuation-shape
# features: <10 caregiver-managed with the fastest beta-cell loss, 10-19
# puberty-driven insulin resistance plus the lowest treatment adherence,
# 20-30 self-managed young adults, 30-45 established routines, 45+
# LADA-adjacent slow-onset autoimmune course (more residual beta-cell
# function, so a smoother expected profile). Right-open so a diagnosis at
# exactly 30 falls in "30-45" rather than "20-30".
_AGE_GROUP_BINS = [0, 10, 20, 30, 45, 150]
_AGE_GROUP_LABELS = ["<10", "10-19", "20-30", "30-45", "45+"]


def age_group_labels(ages) -> pd.Series:
    """
    Bucket age-at-T1D-diagnosis values into clinically motivated bands.

    See the module-level comment above _AGE_GROUP_BINS for the rationale
    behind each boundary.

    Parameters
    ----------
    ages : array-like
        Age-at-diagnosis values (e.g. a "T1DDiagAge" column).

    Returns
    -------
    Ordered Categorical (one of "<10", "10-19", "20-30", "30-45", "45+"),
    same index as *ages* if it is a Series.
    """
    return pd.cut(ages, bins=_AGE_GROUP_BINS, labels=_AGE_GROUP_LABELS, right=False)


def label_patient_groups(
    X_features: pd.DataFrame,
    demo_path: str | None = None,
    age_col: str = "T1DDiagAge",
    sep: str = "|",
) -> pd.DataFrame:
    """
    Attach Gender and age group labels to a feature matrix.

    Parameters
    ----------
    X_features : DataFrame
        One row per patient, indexed by PtID. Rows that are all-NaN
        (patients with no usable DWT segment) are dropped before merging.
    demo_path : str or None
        Path to the demographics file. Defaults to the copy under
        ``data/`` at the repo root, resolved relative to this file.
    age_col : str
        Name of the age column to bucket into AgeGroup (default
        "T1DDiagAge", age at T1D diagnosis). Dataset 2's demographics file
        has no such column; pass "AgeAsOfRandDt" (age at randomization)
        there instead.
    sep : str
        Field separator for demo_path (default "|"; dataset 2's
        demographics file is comma-separated).

    Returns
    -------
    DataFrame indexed by PtID, with X_features' columns plus "Gender" and
    "AgeGroup" (see :func:`age_group_labels`). Patients missing Gender or
    age_col, or absent from the demographics file, are dropped.
    """
    if demo_path is None:
        demo_path = _DEMO_PATH

    df_demo = pd.read_csv(
        demo_path, sep=sep, usecols=["PtID", "Gender", age_col]
    )
    df_demo["AgeGroup"] = age_group_labels(df_demo[age_col])

    return (
        X_features.dropna(how="all")
        .rename_axis("PtID")
        .reset_index()
        .merge(df_demo[["PtID", "Gender", "AgeGroup"]], on="PtID", how="inner")
        .dropna(subset=["Gender", "AgeGroup"])
        .set_index("PtID")
    )


def group_feature_frames(
    X_features: pd.DataFrame,
    by,
    demo_path: str | None = None,
    age_col: str = "T1DDiagAge",
    sep: str = "|",
) -> dict:
    """
    Split a feature matrix into per-group sub-frames, by demographic.

    Parameters
    ----------
    X_features : DataFrame
        One row per patient, indexed by PtID.
    by : str or list of str
        "Gender", "AgeGroup", or a list of both to split on the cartesian
        combination (e.g. ["AgeGroup", "Gender"]).
    demo_path, age_col, sep
        Passed through to :func:`label_patient_groups`.

    Returns
    -------
    dict mapping each group's label (str, or tuple of str when *by* is a
    list) to the feature-only DataFrame (X_features' original columns,
    restricted to that group's patients). Only groups with at least one
    patient are included.
    """
    df_labeled = label_patient_groups(
        X_features, demo_path=demo_path, age_col=age_col, sep=sep
    )
    feature_cols = list(X_features.columns)

    return {
        key: sub[feature_cols]
        for key, sub in df_labeled.groupby(by, observed=True)
    }

def plot_projections(spaces, n_neighbors=6, random_state=42):
    """
    Project each feature space to 2D with both PCA and UMAP, as one
    comparable grid: PCA on the top row, UMAP on the bottom, one column
    per feature space.

    Each space is fit independently — these are alternative representations
    of the same patients, not subsets of a shared population, so unlike
    :func:`plot_group_projections` there is no pooled embedding to share.

    Parameters
    ----------
    spaces : dict mapping space name -> feature-only DataFrame
        e.g. {"X_rc": X_rc, "X_rc_log": X_rc_log, "X_mc": X_mc}. The key
        is used verbatim as the column's title, so every sub-plot is
        labelled from the same source as the data it draws.
    n_neighbors : int
        UMAP's n_neighbors, capped at n_samples - 1 per space.
    random_state : int
        Seeds UMAP so repeated runs give the same embedding.
    """
    names = list(spaces.keys())
    n = len(names)
    fig, axes = plt.subplots(2, n, figsize=(4.5 * n, 8.5), squeeze=False)
    fig.suptitle("2D projections of the DWT feature spaces",
                 fontsize=13, fontweight="bold")

    for col, name in enumerate(names):
        X = spaces[name]
        n_samples = len(X)

        ax_pca = axes[0, col]
        X_pca = PCA(n_components=2).fit_transform(X)
        ax_pca.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7, s=14)
        ax_pca.set_title(f"{name}  (n={n_samples})\nPCA")
        ax_pca.set_xlabel("Principal Component 1")
        ax_pca.set_ylabel("Principal Component 2")

        ax_umap = axes[1, col]
        k = min(n_neighbors, n_samples - 1)
        if k >= 2:
            X_umap = umap.UMAP(
                n_components=2, metric="euclidean",
                random_state=random_state, n_neighbors=k,
            ).fit_transform(X)
            ax_umap.scatter(X_umap[:, 0], X_umap[:, 1],
                            alpha=0.7, s=14, color="darkorange")
        else:
            ax_umap.text(0.5, 0.5, "too few points\nfor UMAP",
                         ha="center", va="center")
        ax_umap.set_title(f"UMAP (n_neighbors={k})")
        ax_umap.set_xlabel("UMAP Dimension 1")
        ax_umap.set_ylabel("UMAP Dimension 2")

    plt.tight_layout()
    plt.show()


def plot_group_projections(groups, dataset_name, by_label, n_neighbors=6):
    """
    Replicate the Latent Group visualization (PCA + UMAP) for each group
    in *groups*, side by side.  PCA is fit independently within each group,
    while UMAP is fit once on the full (pooled) feature matrix so that the
    learned manifold is shared across groups; each sub-plot then shows only
    its group's slice of the global embedding.

    groups : dict mapping group label -> feature-only DataFrame
        (e.g. the output of group_feature_frames).
    dataset_name : str used in the figure title (e.g. "X_rc").
    by_label : str describing the grouping criterion (e.g. "AgeGroup").
    """
    labels = list(groups.keys())
    n = len(labels)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), squeeze=False)
    fig.suptitle(f"{dataset_name} — latent groups by {by_label}",
                 fontsize=13, fontweight="bold")

    # Fit UMAP once on the full (pooled) feature matrix so every sub-plot
    # shares the same learned embedding; each group is then just a slice.
    combined = pd.concat(list(groups.values()))
    n_total = len(combined)
    X_umap_all = None
    k_all = min(n_neighbors, n_total - 1)
    if k_all >= 2:
        X_umap_all = umap.UMAP(
            n_components=2, metric="euclidean", random_state=42,
            n_neighbors=k_all, init="random",
        ).fit_transform(combined)

    offset = 0
    for col, label in enumerate(labels):
        X_g = groups[label]
        n_g = len(X_g)

        ax_pca = axes[0, col]
        if n_g >= 2:
            X_pca = PCA(n_components=2).fit_transform(X_g)
            ax_pca.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7, s=14)
        ax_pca.set_title(f"{label}  (n={n_g})\nPCA")
        ax_pca.set_xlabel("PC1")
        ax_pca.set_ylabel("PC2")

        ax_umap = axes[1, col]
        if X_umap_all is not None:
            ax_umap.scatter(X_umap_all[offset:offset + n_g, 0],
                            X_umap_all[offset:offset + n_g, 1],
                            alpha=0.7, s=14, color="darkorange")
        else:
            ax_umap.text(0.5, 0.5, "too few points\nfor UMAP", ha="center", va="center")
        ax_umap.set_title("UMAP")
        ax_umap.set_xlabel("Dim 1")
        ax_umap.set_ylabel("Dim 2")

        offset += n_g

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Missingness mechanism diagnostics
# ---------------------------------------------------------------------------

def _missingness_facets(isnan: np.ndarray) -> tuple[float, float, float]:
    """
    Summarize one patient's NaN pattern as three [0, 1] facets.

    Run-length-encodes the boolean sequence once (a run is a maximal
    stretch that is either all-NaN or all-present) and derives all three
    facets from it, so they describe complementary aspects of the same gap
    structure rather than needing separate passes:

    pct_missing : float
        Fraction of all positions that are NaN. Overall completeness.
    longest_gap_frac : float
        Length of the single longest NaN run, as a fraction of the total
        series length. High when one dominant dropout accounts for most of
        the record, regardless of how much is missing overall.
    frag_frac : float
        1 - (longest NaN run / total NaN count): what fraction of the
        missing time falls *outside* the single worst gap. 0 when all
        missingness is one contiguous block (however long); approaches 1
        as the same amount of missingness is spread across many separate
        episodes instead. Deliberately not "fraction of runs that are NaN
        runs" -- gap and present runs necessarily alternate and so are
        always within one of each other in count, which would make that
        ratio hover near 0.5 regardless of true fragmentation.

    Both gap-shape facets are defined as 0 when there is no missing data at
    all (nothing to concentrate or spread out).
    """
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
    """
    Per-patient CGM missingness profile, as three continuous [0, 1] facets.

    df_dia_dia has no single column whose presence/absence represents "this
    patient's data is missing" -- the missingness is spread across many
    CGM_XXX columns over many day-rows per patient. This concatenates each
    patient's days end-to-end (via :func:`concatenate_days`) and summarizes
    the resulting NaN pattern with :func:`_missingness_facets`, collapsing
    to one row per patient -- the same grain as df_demo_life and a pivoted
    df_sample_results, so the result can be joined directly onto them and
    passed to :func:`analyze_missingness_dependence` with
    target_is_indicator=True.

    concatenate_days right-pads every patient's row with NaN out to the
    *cohort's* widest patient, so that all rows share one matrix shape.
    That trailing padding is a shape artifact, not missing data -- a
    patient monitored for 7 days is not "83% missing" just because the
    longest patient in this cohort recorded 59 days. Each patient's row is
    therefore trimmed back to their own [min day, max day] span (the same
    span concatenate_days itself fills gaps within) before computing
    facets, so only genuine within-patient gaps count.

    Parameters
    ----------
    df_dia_dia : DataFrame
        One row per (patient, day), as consumed by :func:`concatenate_days`.
    id_col, day_col, value_prefix
        Passed through to :func:`concatenate_days`.

    Returns
    -------
    DataFrame indexed by id_col, with columns "pct_missing",
    "longest_gap_frac", "frag_frac" (see :func:`_missingness_facets`).
    """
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


def compute_dia_value_features(
    df_dia_dia: pd.DataFrame,
    id_col: str = "PtID",
    value_prefix: str = "CGM_",
    smooth_slots: int = 12,
    min_readings: int = 288,
    min_slots: int = 240,
) -> pd.DataFrame:
    """
    Per-patient summary of the CGM *values*, as three continuous targets.

    The companion to :func:`compute_dia_missingness_features`, which
    summarizes *whether* a reading is there. This summarizes *what the
    readings are*, at the same one-row-per-patient grain, so both can be
    joined onto the demographics/lab frame and screened with the same
    machinery. The distinction matters for imputation: a covariate that
    predicts dropout justifies a MAR assumption, a covariate that predicts
    the values is what could actually make an imputed value more accurate.

    Three facets, chosen to be what a covariate-conditioned imputer would
    have to predict:

    - ``mean_glucose`` -- the patient's average level (mg/dL).
    - ``sd_glucose`` -- their within-patient spread around it.
    - ``diurnal_amplitude`` -- peak-to-trough of their average day.

    No concatenation is needed, unlike the missingness facets: the stored
    day-rows are already aligned on time-of-day, so column *i* is the same
    clock slot for every day and every patient, and averaging down the
    rows gives the patient's mean diurnal profile directly.

    That profile is smoothed with a **circular** ``smooth_slots``-wide
    moving average before the peak-to-trough is read off. Without it,
    ``diurnal_amplitude`` is set by whichever single slot happened to be
    most extreme and becomes a second, noisier measurement of
    ``sd_glucose``; with it, the facet measures the rhythm rather than the
    noise. The wrap-around matters because midnight is not an edge of the
    day -- slot 0 and slot 287 are five minutes apart.

    Every statistic is NaN-aware, computed from observed cells only. This
    is deliberate and load-bearing when the result is used to justify an
    imputation design: no imputed value ever enters a target here.

    Parameters
    ----------
    df_dia_dia : DataFrame
        One row per (patient, day), with intraday columns named
        f"{value_prefix}{i:03d}".
    smooth_slots : int
        Width of the circular moving average over the diurnal profile
        (default 12 = one hour at 5-minute resolution).
    min_readings : int
        A patient with fewer observed readings than this gets NaN for all
        three facets (default 288 = one day's worth).
    min_slots : int
        A patient whose diurnal profile leaves more than
        ``n_steps - min_slots`` clock slots wholly unobserved gets NaN for
        ``diurnal_amplitude`` only -- the level and spread are still
        estimable from a patchy record, an amplitude is not.

    Returns
    -------
    DataFrame indexed by id_col, with columns "mean_glucose",
    "sd_glucose", "diurnal_amplitude".
    """
    value_cols = sorted(
        (c for c in df_dia_dia.columns if c.startswith(value_prefix)),
        key=lambda c: int(c[len(value_prefix):]),
    )
    n_steps = len(value_cols)
    k = smooth_slots

    records = []
    for pt_id, group in df_dia_dia.groupby(id_col, sort=True):
        block = group[value_cols].to_numpy(dtype=float)
        if np.isfinite(block).sum() < min_readings:
            records.append((pt_id, np.nan, np.nan, np.nan))
            continue

        mean_glucose = float(np.nanmean(block))
        sd_glucose = float(np.nanstd(block, ddof=1))

        with warnings.catch_warnings():       # all-NaN clock slots are expected
            warnings.simplefilter("ignore", RuntimeWarning)
            profile = np.nanmean(block, axis=0)

        if np.isfinite(profile).sum() < min_slots:
            amplitude = np.nan
        else:
            wrapped = pd.Series(np.concatenate([profile[-k:], profile, profile[:k]]))
            smoothed = (wrapped.rolling(k, center=True, min_periods=1)
                        .mean().to_numpy()[k:k + n_steps])
            amplitude = float(np.nanmax(smoothed) - np.nanmin(smoothed))

        records.append((pt_id, mean_glucose, sd_glucose, amplitude))

    return pd.DataFrame.from_records(
        records, columns=[id_col, "mean_glucose", "sd_glucose", "diurnal_amplitude"]
    ).set_index(id_col)


def analyze_missingness_dependence(
    df: pd.DataFrame,
    target_cols: list[str],
    predictor_cols: list[str],
    alpha: float = 0.05,
    target_is_indicator: bool = False,
    scale=1.0,
) -> dict:
    """
    Test whether missingness in target_cols depends on predictor_cols.

    For each column in target_cols, regresses that column's missingness
    against predictor_cols on the logit scale. A predictor with a
    significant coefficient means the probability of the target being
    missing varies systematically with that predictor — evidence against
    MCAR (missing completely at random) and consistent with MAR (missing at
    random, i.e. the missingness depends on other observed variables). No
    predictor reaching significance is consistent with (but does not prove)
    MCAR for that target.

    By default (target_is_indicator=False) target_cols are raw data columns
    and the regressed quantity is their own missingness indicator (1 =
    missing, 0 = present), fit with standard binary logistic regression
    (statsmodels Logit) — this is the right mode when target_cols and
    predictor_cols live in the same table, one row per observational unit.

    Set target_is_indicator=True when target_cols are already a
    missingness *measure* you computed yourself — for example a per-patient
    fraction of missing readings from a column that itself has no natural
    per-row "present/missing" reading (a wide multi-column time series like
    CGM data has no single column whose presence represents "this patient's
    data is missing"; the fraction missing across all of it does). In this
    mode target_cols' raw values are used as-is (no .isna() derivation) and
    fit with a Binomial-family GLM on the logit link, which — unlike Logit —
    accepts a continuous response in [0, 1] and reduces to standard logistic
    regression when the response happens to be strictly 0/1. This keeps the
    continuous measure (e.g. exact fraction missing) intact instead of
    forcing a threshold cut that would throw away information.

    The design matrix (predictor_cols) is built once and reused across all
    target_cols, since it does not depend on which column is being tested.
    Numeric predictors are median-imputed, categorical predictors are
    mode-imputed then one-hot encoded (first level dropped to avoid
    collinearity with the intercept) — this is what lets the regression run
    even when predictor_cols itself has missing values.

    Parameters
    ----------
    df : DataFrame
        Must contain target_cols and predictor_cols.
        target_is_indicator=False: target_cols are read for their
            missingness pattern only (values are never used).
        target_is_indicator=True: target_cols are read for their values
            directly, which must already be in [0, 1].
    target_cols : list of str
        Columns whose missingness mechanism is under test.
    predictor_cols : list of str
        Candidate explanatory variables for that missingness.
    alpha : float
        Significance threshold applied to each predictor's p-value to set
        "significant" in the summary (default 0.05).
    target_is_indicator : bool
        See above (default False).
    scale : float or {"X2", "dev"}
        GLM dispersion, used only when target_is_indicator=True. The
        default 1.0 is the textbook binomial assumption: variance is
        exactly mu*(1-mu), as it is for a count of Bernoulli trials. A
        continuous proportion has no reason to obey that, and when it does
        not, every standard error here is wrong by a constant factor. Pass
        "X2" to estimate dispersion from the Pearson chi-square instead
        (quasi-binomial). For the CGM missingness facets that estimate
        comes out near 0.15 -- heavily *under*-dispersed, which means the
        fixed-scale fit is markedly conservative rather than anti-
        conservative. See :mod:`src.missingness_predictors`, which
        defaults the other way.

    Returns
    -------
    dict with:
        "summary" : DataFrame, one row per (target, predictor) pair, with
            columns "target", "predictor", "coef", "std_err", "z",
            "p_value", "odds_ratio", "significant", "n_obs", "n_missing",
            "pct_missing", "note". A target with no variation in its
            regressed quantity or a model that failed to fit gets a single
            row with predictor-related fields NaN and "note" explaining why
            — no coefficients can be estimated in that case. "n_missing"
            and "pct_missing" are the target's own sum and mean*100 in both
            modes (a literal missing-row count when target_is_indicator is
            False; the target measure's own total/average otherwise).
        "models" : dict mapping each target_col to its fitted statsmodels
            results (Logit, or GLM under target_is_indicator=True — both
            expose .params/.pvalues/.bse/.summary() the same way, for
            inspecting the full fit, confidence intervals, etc.), or None
            where no model was fit.
    """
    predictors = df[predictor_cols].copy()

    # A column with zero observed values carries no information and can't be
    # imputed from; SimpleImputer silently drops such columns from its output
    # (rather than filling them), which would misalign the column-count of
    # predictors[numeric_cols] = ...fit_transform(...) below. Drop them here
    # instead, explicitly, so the rest of the design matrix still builds.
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
                # GLM's IRLS fitter doesn't raise on a rank-deficient design
                # the way Logit's Newton-Raphson does -- it just warns and
                # returns finite-looking but unidentified coefficients.
                # Promote that warning to an exception so a bad fit is still
                # reported as a failure rather than silently trusted.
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

# ---------------------------------------------------------------------------
# Gap-length distribution (cohort exploration)
# ---------------------------------------------------------------------------

# Duration bands in minutes, as (upper_bound_inclusive, label). Chosen so the
# boundaries mean something to a reader of CGM data rather than being round
# numbers of samples: one reading, a few readings, up to an hour, a few hours,
# most of a working day, up to a day, more than a day.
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
    """
    Distribution of real CGM dropout lengths across the cohort.

    Run-length-encodes every patient's NaN pattern and bins the resulting
    gap lengths into :data:`GAP_BANDS`, reporting each band twice: how many
    *gaps* fall in it, and how much *missing time* it accounts for. Those
    two are not the same story and the difference is the point -- CGM
    dropout is dominated numerically by single dropped readings while the
    missing time is dominated by a small number of long sensor-off
    periods, and an imputer only ever feels the second.

    Each patient's row is trimmed to their own [min day, max day] span
    before encoding, for the same reason
    :func:`compute_dia_missingness_features` does it:
    :func:`concatenate_days` right-pads every row out to the *cohort's*
    widest patient so the matrix stays rectangular, and that padding is a
    shape artifact rather than a dropout. Left in, it contributes one
    enormous fake gap per short-recording patient -- on Dataset 1 that is
    89% of the total gap mass and it lands entirely in the top band.

    Parameters
    ----------
    df_dia_dia : DataFrame
        One row per (patient, day), as consumed by :func:`concatenate_days`.
    id_col, day_col, value_prefix
        Passed through to :func:`concatenate_days`.

    Returns
    -------
    DataFrame, one row per band: "band", "n_gaps", "pct_gaps",
    "missing_steps", "pct_missing_time", "hours". Carries the raw run
    lengths (in steps) as ``attrs["lengths"]`` and the sampling interval as
    ``attrs["minutes_per_step"]``, for callers wanting the unbinned data.
    """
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


def plot_gap_distribution(summary: pd.DataFrame, dataset_name: str = "", ax=None):
    """
    The two distributions of :func:`gap_length_distribution`, side by side.

    Both series are percentages on one shared axis -- share of gaps and
    share of missing time -- so they can be read against each other
    directly. Only each series' own maximum is labelled; the axis carries
    the rest.

    The shape to look for is the two peaks sitting at opposite ends. That
    is the whole argument for the gap-realistic masking scheme used in the
    imputation comparison: masking scattered individual readings recreates
    the left peak, which is most of the *gaps* and almost none of the
    *missing time* an imputer actually has to cover.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9.5, 4.6))

    x = np.arange(len(summary))
    width = 0.38
    series = [
        ("pct_gaps", "share of gaps", "#2a78d6"),
        ("pct_missing_time", "share of missing time", "#eb6834"),
    ]

    for i, (col, label, color) in enumerate(series):
        offset = (i - 0.5) * width
        ax.bar(x + offset, summary[col], width * 0.94, label=label,
               color=color, zorder=3)
        peak = int(summary[col].idxmax())
        ax.annotate(f"{summary[col].iloc[peak]:.0f}%",
                    xy=(peak + offset, summary[col].iloc[peak]),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.5,
                    color="#0b0b0b", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(summary["band"], color="#52514e")
    ax.set_xlabel("gap length", color="#52514e", labelpad=8)
    ax.set_ylabel("% of cohort total", color="#52514e", labelpad=8)
    ax.set_title("Real CGM dropout: most gaps are brief, most missing time is not",
                 color="#0b0b0b", fontsize=11.5, loc="left",
                 pad=26 if dataset_name else 12)
    if dataset_name:
        ax.text(0, 1.02, dataset_name, transform=ax.transAxes,
                color="#52514e", fontsize=9.5, va="bottom")

    ax.yaxis.grid(True, color="#e6e6e3", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d6d6d2")
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncols=2)
    ax.margins(y=0.16)
    return ax
