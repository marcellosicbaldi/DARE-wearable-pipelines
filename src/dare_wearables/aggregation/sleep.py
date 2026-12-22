from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from dare_wearables.common.time import parse_times, LOCAL_ZONE


DEFAULT_VISIT = "T0"
SLEEP_WEAR_POLICY = "sleep-wear-observed-support-v2"

AGGREGATION_METHODS = ("mean", "median")
AggregationMethod = Literal["mean", "median"]
WearWindow = Literal["guider", "spt"]

GUIDER_ORDER = ("sleep_diary", "HDCZA", "lower_back_tib")
GUIDER_COLUMN_PREFIX = {
    "sleep_diary": "sleep_diary",
    "HDCZA": "hdcza",
    "lower_back_tib": "lower_back",
}
GUIDER_ALIASES = {
    "sleep_diary": "sleep_diary",
    "sleep diary": "sleep_diary",
    "diary": "sleep_diary",
    "hdcza": "HDCZA",
    "lower_back_tib": "lower_back_tib",
    "lower back tib": "lower_back_tib",
    "lower_back": "lower_back_tib",
    "lower back": "lower_back_tib",
}

TIME_OF_DAY_COLUMNS = {
    "guider_start": "guider_start_clock_h",
    "guider_end": "guider_end_clock_h",
    "spt_start": "spt_start_clock_h",
    "spt_end": "spt_end_clock_h",
}
DURATION_MIN_COLUMNS = {
    "TST": "tst_min",
    "WASO": "waso_min",
    "longest_bout": "longest_sleep_bout_min",
    "max_wake_gap": "longest_wake_bout_min",
    "spt_dur": "spt_duration_min",
}
NUMERIC_SLEEP_COLUMNS = {
    "sleep_efficiency": "sleep_efficiency",
    "n_awakenings": "n_awakenings",
    "fragmentation_awakenings_per_hour_tst": "sleep_fragmentation_awakenings_per_hour_tst",
}

CIRCADIAN_COLUMNS = (
    "IS",
    "IV",
    "L5VALUE",
    "L5TIME_num",
    "L5TIME_clock",
    "M5VALUE",
    "M5TIME_num",
    "M5TIME_clock",
    "cosinor_timeOffsetHours",
    "cosinor_mes",
    "cosinor_amp",
    "cosinor_acrophase",
    "cosinor_acrotime",
    "cosinor_days",
    "MESOR_log1p_mg",
    "Amplitude_log1p_mg",
    "Phase_rad_series_start",
    "Acrotime_hour",
    "Cosinor_n_days_used",
    "Cosinor_n_valid_minutes",
)

_CLOCK_RE = re.compile(
    r"(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:\.(?P<fraction>\d+))?)?"
)


def _normalize_guider_source(value: object) -> str | None:
    key = str(value).strip().lower()
    return GUIDER_ALIASES.get(key)


def _is_true(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def _aggregate_numeric(series: pd.Series, method: AggregationMethod) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return np.nan
    if method == "mean":
        return float(values.mean())
    if method == "median":
        return float(values.median())
    raise ValueError(f"Unsupported aggregation method: {method!r}")


def _aggregate_timedelta_minutes(series: pd.Series, method: AggregationMethod) -> float:
    values = pd.to_timedelta(series, errors="coerce").dt.total_seconds().dropna() / 60.0
    if values.empty:
        return np.nan
    if method == "mean":
        return float(values.mean())
    if method == "median":
        return float(values.median())
    raise ValueError(f"Unsupported aggregation method: {method!r}")


def _extract_clock_seconds(series: pd.Series) -> pd.Series:
    parsed = parse_times(series, naive_zone=LOCAL_ZONE, role="sleep clock", errors="coerce")
    local = parsed.dt.tz_convert(LOCAL_ZONE)
    return local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second + local.dt.microsecond / 1e6


def _aggregate_clock_hours(
    series: pd.Series,
    method: AggregationMethod,
    *,
    anchor_hour: float = 12.0,
) -> float:
    seconds_in_day = 24 * 60 * 60
    anchor_seconds = anchor_hour * 60 * 60
    seconds = _extract_clock_seconds(series).dropna()
    if seconds.empty:
        return np.nan

    shifted = (seconds - anchor_seconds) % seconds_in_day
    if method == "mean":
        aggregated = float(shifted.mean())
    elif method == "median":
        aggregated = float(shifted.median())
    else:
        raise ValueError(f"Unsupported aggregation method: {method!r}")

    return ((aggregated + anchor_seconds) % seconds_in_day) / 3600.0


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    return parse_times(series, naive_zone=LOCAL_ZONE, role="sleep output datetime", errors="coerce")


def _aggregate_sol_minutes(sleep_rows: pd.DataFrame, method: AggregationMethod) -> float:
    spt_start = _parse_datetime_series(sleep_rows["spt_start"])
    guider_start = _parse_datetime_series(sleep_rows["guider_start"])
    sol_min = (spt_start - guider_start).dt.total_seconds() / 60.0
    return _aggregate_numeric(sol_min, method)


def _aggregate_spt_duration_minutes(sleep_rows: pd.DataFrame, method: AggregationMethod) -> float:
    """Aggregate elapsed nightly SPT duration, never differences of mean clocks."""
    if {"spt_start", "spt_end"}.issubset(sleep_rows):
        start = _parse_datetime_series(sleep_rows["spt_start"])
        end = _parse_datetime_series(sleep_rows["spt_end"])
        minutes = (end - start).dt.total_seconds() / 60.0
    elif "spt_dur" in sleep_rows:
        minutes = pd.to_timedelta(sleep_rows["spt_dur"], errors="coerce").dt.total_seconds() / 60.0
    else:
        return np.nan
    return _aggregate_numeric(minutes.where(minutes.gt(0) & np.isfinite(minutes)), method)


def _sleep_columns_for_guider(guider_source: str) -> list[str]:
    prefix = GUIDER_COLUMN_PREFIX[guider_source]
    columns = [f"{prefix}_n_valid_nights"]
    columns.extend(f"{prefix}_{name}" for name in TIME_OF_DAY_COLUMNS.values())
    columns.extend(f"{prefix}_{name}" for name in DURATION_MIN_COLUMNS.values())
    columns.extend(f"{prefix}_{name}" for name in NUMERIC_SLEEP_COLUMNS.values())
    if guider_source == "lower_back_tib":
        columns.append(f"{prefix}_sol_min")
    return columns


def _output_columns() -> list[str]:
    columns = ["subject", "visit"]
    for guider_source in GUIDER_ORDER:
        columns.extend(_sleep_columns_for_guider(guider_source))
    columns.extend(f"circadian_{column}" for column in CIRCADIAN_COLUMNS)
    from .sleep_selection import SELECTED_SLEEP_COLUMNS, PRIMARY_SLEEP_METADATA_COLUMNS
    from .nightly_sleep import NIGHTLY_METADATA
    return list(dict.fromkeys(columns + list(SELECTED_SLEEP_COLUMNS + PRIMARY_SLEEP_METADATA_COLUMNS + NIGHTLY_METADATA)))


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _valid_sleep_rows(sleep_df: pd.DataFrame) -> pd.DataFrame:
    if sleep_df.empty or "guider_source" not in sleep_df.columns:
        return pd.DataFrame()

    out = sleep_df.copy()
    out["_guider_source"] = out["guider_source"].map(_normalize_guider_source)
    out = out.loc[out["_guider_source"].notna()].copy()
    if "spt_found" in out.columns:
        out = out.loc[_is_true(out["spt_found"])].copy()
    if "sleep_metrics_available" in out.columns:
        out = out.loc[_is_true(out["sleep_metrics_available"])].copy()
    elif "sleep_metrics_complete" in out.columns:
        out = out.loc[_is_true(out["sleep_metrics_complete"])].copy()
    return out


def _validate_wear_rule(min_wear_fraction: float | None, wear_window: WearWindow) -> None:
    if wear_window not in {"guider", "spt"}:
        raise ValueError("wear_window must be 'guider' or 'spt'.")
    if min_wear_fraction is not None and (
        not np.isfinite(min_wear_fraction) or not 0 <= min_wear_fraction <= 1
    ):
        raise ValueError("min_wear_fraction must be between 0 and 1, or None.")


def assess_sleep_wear(
    sleep_df: pd.DataFrame,
    nonwear_df: pd.DataFrame,
    *,
    recording_start: pd.Timestamp,
    recording_end: pd.Timestamp,
    unknown_df: pd.DataFrame | None = None,
    min_wear_fraction: float = 0.85,
    wear_window: WearWindow = "guider",
) -> pd.DataFrame:
    """Assess candidate nights using observed coverage minus known nonwear.

    Report both denominators. Guider coverage avoids retaining a short SPT
    fragment after nonwear has removed most of the intended sleep window.
    Internal unknown intervals and time outside the saved recording span supply
    no wear evidence. Unknown/nonwear intersections are counted only as unknown.
    Aware recordings require an explicit (possibly empty) unknown-time audit.
    Naive historical inputs retain their earlier span-only policy when no audit
    exists; this does not establish their absolute time basis.
    """
    _validate_wear_rule(min_wear_fraction, wear_window)
    required = {"guider_start", "guider_end", "spt_start", "spt_end"}
    if missing := required.difference(sleep_df):
        raise ValueError(f"Sleep wear QC requires columns: {sorted(missing)}")
    recording_start, recording_end = pd.Timestamp(recording_start), pd.Timestamp(recording_end)
    if pd.isna(recording_start) or pd.isna(recording_end):
        raise ValueError("Sleep wear QC requires a valid recording start/end span.")
    aware = recording_start.tzinfo is not None
    if aware != (recording_end.tzinfo is not None):
        raise ValueError("Sleep wear QC cannot mix naive and aware recording bounds.")
    if recording_end <= recording_start:
        raise ValueError("Sleep wear QC requires a valid recording start/end span.")
    if aware and unknown_df is None:
        raise ValueError("Aware sleep wear QC requires explicit unknown-time evidence.")

    def timestamp(value, *, coerce=False):
        try:
            parsed = pd.Timestamp(value)
        except (ValueError, TypeError):
            if coerce:
                return pd.NaT
            raise
        if pd.isna(parsed):
            return pd.NaT
        if aware != (parsed.tzinfo is not None):
            raise ValueError("Sleep wear QC cannot mix naive and aware timestamps.")
        return parsed.tz_convert("UTC") if aware else parsed

    def merge(intervals):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged

    def evidence(frame, name):
        if not {"start", "end"}.issubset(frame):
            raise ValueError(f"Sleep wear QC requires {name} start/end columns.")
        intervals = []
        for row in frame.itertuples(index=False):
            try:
                start, end = timestamp(row.start), timestamp(row.end)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Sleep wear QC found an invalid {name} interval: {error}") from error
            if pd.isna(start) or pd.isna(end) or end <= start:
                raise ValueError(f"Sleep wear QC found an invalid {name} interval.")
            intervals.append((start, end))
        return merge(intervals)

    nonwear = evidence(nonwear_df, "nonwear")
    unknown = evidence(unknown_df, "unknown-time") if unknown_df is not None else []
    unavailable = merge(nonwear + unknown)

    def intersection_ns(intervals, start, end):
        if end <= start:
            return 0
        return sum(max(0, (min(right, end) - max(left, start)).value)
                   for left, right in intervals)

    out = sleep_df.copy()
    for window in ("guider", "spt"):
        values = {name: [] for name in (
            "wear_fraction", "wear_minutes", "nonwear_minutes", "unobserved_minutes",
            "internal_unknown_minutes", "recording_edge_unobserved_minutes", "observed_minutes",
        )}
        for row in out.itertuples(index=False):
            start = timestamp(getattr(row, f"{window}_start"), coerce=True)
            end = timestamp(getattr(row, f"{window}_end"), coerce=True)
            if pd.isna(start) or pd.isna(end) or end <= start:
                for column in values.values():
                    column.append(np.nan)
                continue
            duration_ns = (end - start).value
            observed_start, observed_end = max(start, recording_start), min(end, recording_end)
            span_ns = max(0, (observed_end - observed_start).value)
            unknown_ns = intersection_ns(unknown, observed_start, observed_end)
            unavailable_ns = intersection_ns(unavailable, observed_start, observed_end)
            nonwear_ns = unavailable_ns - unknown_ns
            wear_ns = span_ns - unavailable_ns
            values["wear_fraction"].append(wear_ns / duration_ns)
            values["wear_minutes"].append(wear_ns / 60e9)
            values["nonwear_minutes"].append(nonwear_ns / 60e9)
            values["unobserved_minutes"].append((duration_ns - span_ns + unknown_ns) / 60e9)
            values["internal_unknown_minutes"].append(unknown_ns / 60e9)
            values["recording_edge_unobserved_minutes"].append((duration_ns - span_ns) / 60e9)
            values["observed_minutes"].append((span_ns - unknown_ns) / 60e9)
        for name, column in values.items():
            out[f"{window}_{name}"] = column
    fraction = out[f"{wear_window}_wear_fraction"]
    # Both valid bounds are necessary even when only one window supplies the denominator.
    valid_bounds = out[["guider_wear_fraction", "spt_wear_fraction"]].notna().all(axis=1)
    out["sleep_wear_valid"] = valid_bounds & fraction.ge(min_wear_fraction)
    out["sleep_wear_exclusion_reason"] = np.where(
        ~valid_bounds, "invalid_window_bounds",
        np.where(out["sleep_wear_valid"], "", "insufficient_wear"),
    )
    out["sleep_wear_window"] = wear_window
    out["sleep_min_wear_fraction"] = min_wear_fraction
    out["sleep_wear_policy"] = SLEEP_WEAR_POLICY if unknown_df is not None else "sleep-wear-legacy-span-v1"
    out["sleep_unknown_time_evidence"] = "audited_intervals" if unknown_df is not None else "legacy_span_only"
    return out


def assess_subject_sleep_wear(
    sleep_dir: Path, *, min_wear_fraction: float = 0.85, wear_window: WearWindow = "guider",
) -> pd.DataFrame:
    """Load saved coverage evidence explicitly; missing files cannot pass QC."""
    sleep_dir = Path(sleep_dir)
    candidates = _valid_sleep_rows(_read_csv_if_exists(sleep_dir / "sleep_output_all_guiders.csv"))
    if candidates.empty:
        return candidates
    nonwear_path = sleep_dir / "sleep_nonwear_windows.csv"
    info_path = sleep_dir / "recording_info.csv"
    for path in (nonwear_path, info_path):
        if not path.is_file():
            raise FileNotFoundError(f"Sleep wear QC requires {path}; refresh the saved sleep inputs.")
    info = pd.read_csv(info_path)
    if len(info) != 1 or not {"start_time", "end_time"}.issubset(info):
        raise ValueError(f"{info_path}: sleep wear QC requires one recording start/end row.")
    recording_start = pd.Timestamp(info.iloc[0]["start_time"])
    recording_end = pd.Timestamp(info.iloc[0]["end_time"])
    if info.iloc[0].get("time_policy") == "utc-acquisition-v1" and (
            recording_start.tzinfo is None or recording_end.tzinfo is None):
        raise ValueError(f"{info_path}: UTC acquisition policy requires aware recording bounds.")
    unknown_path = sleep_dir / "sleep_unknown_time.csv"
    requires_audit = (recording_start.tzinfo is not None or recording_end.tzinfo is not None
                      or info.iloc[0].get("time_policy") == "utc-acquisition-v1")
    if requires_audit and not unknown_path.is_file():
        raise FileNotFoundError(f"Sleep wear QC requires {unknown_path}; unknown recording time is not wear.")
    unknown = pd.read_csv(unknown_path) if unknown_path.is_file() else None
    # The final sample supplies support through one sampling period after its timestamp.
    if "accel_freq_hz" in info:
        frequency = pd.to_numeric(info.iloc[0]["accel_freq_hz"], errors="coerce")
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError(f"{info_path}: invalid accel_freq_hz for recording coverage.")
        recording_end += pd.Timedelta(seconds=1 / frequency)
    return assess_sleep_wear(
        candidates, pd.read_csv(nonwear_path),
        recording_start=recording_start, recording_end=recording_end, unknown_df=unknown,
        min_wear_fraction=min_wear_fraction, wear_window=wear_window,
    )


def _add_empty_sleep_values(row: dict[str, object], guider_source: str) -> None:
    prefix = GUIDER_COLUMN_PREFIX[guider_source]
    row[f"{prefix}_n_valid_nights"] = 0
    for output_name in TIME_OF_DAY_COLUMNS.values():
        row[f"{prefix}_{output_name}"] = np.nan
    for output_name in DURATION_MIN_COLUMNS.values():
        row[f"{prefix}_{output_name}"] = np.nan
    for output_name in NUMERIC_SLEEP_COLUMNS.values():
        row[f"{prefix}_{output_name}"] = np.nan
    if guider_source == "lower_back_tib":
        row[f"{prefix}_sol_min"] = np.nan


def _add_sleep_values(
    row: dict[str, object],
    sleep_df: pd.DataFrame,
    *,
    guider_source: str,
    method: AggregationMethod,
) -> None:
    prefix = GUIDER_COLUMN_PREFIX[guider_source]
    source_rows = sleep_df.loc[sleep_df["_guider_source"] == guider_source].copy()
    row[f"{prefix}_n_valid_nights"] = int(len(source_rows))

    if source_rows.empty:
        _add_empty_sleep_values(row, guider_source)
        return

    for source_column, output_name in TIME_OF_DAY_COLUMNS.items():
        row[f"{prefix}_{output_name}"] = (
            _aggregate_clock_hours(source_rows[source_column], method)
            if source_column in source_rows.columns
            else np.nan
        )
    for source_column, output_name in DURATION_MIN_COLUMNS.items():
        if source_column == "spt_dur":
            row[f"{prefix}_{output_name}"] = _aggregate_spt_duration_minutes(source_rows, method)
            continue
        row[f"{prefix}_{output_name}"] = (
            _aggregate_timedelta_minutes(source_rows[source_column], method)
            if source_column in source_rows.columns
            else np.nan
        )
    for source_column, output_name in NUMERIC_SLEEP_COLUMNS.items():
        row[f"{prefix}_{output_name}"] = (
            _aggregate_numeric(source_rows[source_column], method)
            if source_column in source_rows.columns
            else np.nan
        )
    if guider_source == "lower_back_tib":
        row[f"{prefix}_sol_min"] = _aggregate_sol_minutes(source_rows, method)


def _add_circadian_values(row: dict[str, object], circadian_df: pd.DataFrame) -> None:
    if circadian_df.empty:
        for column in CIRCADIAN_COLUMNS:
            row[f"circadian_{column}"] = np.nan
        return

    first_row = circadian_df.iloc[0]
    for column in CIRCADIAN_COLUMNS:
        row[f"circadian_{column}"] = first_row[column] if column in circadian_df.columns else np.nan


def _discover_sleep_dirs(
    silver_root: Path,
    *,
    visit: str,
    sleep_subdir: Path,
) -> list[tuple[str, Path]]:
    pattern = str(Path("*") / visit / sleep_subdir / "sleep_output_all_guiders.csv")
    sleep_files = sorted(silver_root.glob(pattern))
    return [(path.parents[3].name, path.parent) for path in sleep_files]


def aggregate_subject_sleep(
    subject: str,
    visit: str,
    sleep_dir: Path,
    *,
    method: AggregationMethod,
    min_wear_fraction: float | None = None,
    wear_window: WearWindow = "guider",
) -> dict[str, object]:
    _validate_wear_rule(min_wear_fraction, wear_window)
    row: dict[str, object] = {"subject": str(subject), "visit": str(visit)}
    if min_wear_fraction is None:
        sleep_df = _valid_sleep_rows(_read_csv_if_exists(sleep_dir / "sleep_output_all_guiders.csv"))
    else:
        sleep_df = assess_subject_sleep_wear(
            sleep_dir, min_wear_fraction=min_wear_fraction, wear_window=wear_window,
        )
        if not sleep_df.empty:
            sleep_df = sleep_df.loc[sleep_df["sleep_wear_valid"]]
    circadian_df = _read_csv_if_exists(sleep_dir / "circadian_metrics.csv")

    for guider_source in GUIDER_ORDER:
        if sleep_df.empty:
            _add_empty_sleep_values(row, guider_source)
        else:
            _add_sleep_values(row, sleep_df, guider_source=guider_source, method=method)
    _add_circadian_values(row, circadian_df)
    from .nightly_sleep import select_sleep_nights, aggregate_selected_sleep
    required = ['subject', 'visit', 'guider_source', 'spt_start', 'spt_end', 'sleep_wear_valid']
    candidates = sleep_df.assign(subject=str(subject), visit=str(visit))
    if 'sleep_wear_valid' not in candidates:
        candidates['sleep_wear_valid'] = True  # Explicit min_wear_fraction=None API.
    candidates = candidates.reindex(columns=list(dict.fromkeys([*candidates.columns, *required])))
    chosen, _ = select_sleep_nights(candidates)
    primary = aggregate_selected_sleep(chosen, pd.DataFrame([{'subject': str(subject), 'visit': str(visit)}]), method=method)
    row.update(primary.iloc[0].to_dict())
    return row


def aggregate_sleep(
    silver_root: str | Path,
    *,
    visit: str = DEFAULT_VISIT,
    sleep_subdir: str | Path,
    method: AggregationMethod = "mean",
    min_wear_fraction: float | None = None,
    wear_window: WearWindow = "guider",
) -> pd.DataFrame:
    _validate_wear_rule(min_wear_fraction, wear_window)
    silver_root = Path(silver_root).expanduser()
    sleep_subdir = Path(sleep_subdir)
    if method not in AGGREGATION_METHODS:
        raise ValueError(f"method must be one of {AGGREGATION_METHODS}; got {method!r}")

    rows = [
        aggregate_subject_sleep(
            subject, visit, sleep_dir, method=method,
            min_wear_fraction=min_wear_fraction, wear_window=wear_window,
        )
        for subject, sleep_dir in _discover_sleep_dirs(
            silver_root,
            visit=visit,
            sleep_subdir=sleep_subdir,
        )
    ]
    return pd.DataFrame(rows).reindex(columns=_output_columns()).sort_values("subject").reset_index(drop=True)


def sleep_assumption_summary(audit: pd.DataFrame) -> pd.DataFrame:
    """Keep assumed and observed sleep distinct over the same wear-valid nights."""
    columns = ["subject", "visit", "guider_source", "n_wear_valid_nights", "n_assumed_sleep_nights",
               "assumed_sleep_minutes_total", "unknown_minutes_total", "observed_tst_mean_min",
               "observed_tst_median_min", "observed_waso_mean_min", "observed_waso_median_min",
               "assumption_metadata_available", "sleep_time_support_policies"]
    if audit.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for keys, group in audit.groupby(["subject", "visit", "guider_source"], dropna=False, sort=True):
        valid = group.loc[_is_true(group.sleep_wear_valid)]
        available = {"assumed_sleep_seconds", "sleep_point_estimate_basis", "observed_tst",
                     "observed_wake"}.issubset(group)
        row = dict(zip(columns[:3], keys))
        row.update(n_wear_valid_nights=len(valid), assumption_metadata_available=available,
                   sleep_time_support_policies=";".join(sorted(group.get(
                       "sleep_time_support_policy", pd.Series(dtype=str)).dropna().astype(str).unique())))
        row.update({name: np.nan for name in columns[4:11]})
        if available:
            assumed = pd.to_numeric(valid.assumed_sleep_seconds, errors="coerce")
            row.update(n_assumed_sleep_nights=int(assumed.gt(0).sum()),
                       assumed_sleep_minutes_total=float(assumed.sum()) / 60.)
            if "unknown_time_seconds" in valid:
                row["unknown_minutes_total"] = float(pd.to_numeric(
                    valid.unknown_time_seconds, errors="coerce").sum()) / 60.
            for source, target in (("observed_tst", "observed_tst"), ("observed_wake", "observed_waso")):
                for method in AGGREGATION_METHODS:
                    row[f"{target}_{method}_min"] = _aggregate_timedelta_minutes(valid[source], method)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def write_sleep_exports(
    silver_root: str | Path,
    *,
    visit: str = DEFAULT_VISIT,
    output_dir: str | Path | None = None,
    sleep_subdir: str | Path,
    min_wear_fraction: float | None = None,
    wear_window: WearWindow = "guider",
) -> tuple[Path, Path, pd.DataFrame, pd.DataFrame]:
    silver_root = Path(silver_root).expanduser()
    output_dir = Path(output_dir).expanduser() if output_dir is not None else silver_root / "aggregation"
    output_dir.mkdir(parents=True, exist_ok=True)

    mean_df = aggregate_sleep(silver_root, visit=visit, sleep_subdir=sleep_subdir, method="mean",
                              min_wear_fraction=min_wear_fraction, wear_window=wear_window)
    median_df = aggregate_sleep(silver_root, visit=visit, sleep_subdir=sleep_subdir, method="median",
                                min_wear_fraction=min_wear_fraction, wear_window=wear_window)

    mean_path = output_dir / f"sleep_{visit}_mean.csv"
    median_path = output_dir / f"sleep_{visit}_median.csv"
    mean_df.to_csv(mean_path, index=False)
    median_df.to_csv(median_path, index=False)
    (output_dir / f"sleep_{visit}_aggregation.json").write_text(json.dumps({
        'sleep_selection_policy': 'nightly-diary-hdcza-v1',
        "sleep_wear_policy": SLEEP_WEAR_POLICY,
        "min_wear_fraction": min_wear_fraction,
        "wear_window": wear_window,
        "coverage": "elapsed window minus recording edges and union of internal unknown/nonwear intervals",
        "unknown_time": "never classified as wear or nonwear; aware inputs require saved interval evidence",
        "historical_inputs": "naive files without an unknown-time audit retain explicitly labelled legacy span-only coverage",
        "participant_count": len(median_df),
        "sleep_subdir": str(sleep_subdir),
    }, indent=2) + "\n")
    if min_wear_fraction is not None:
        audit_frames = []
        for subject, sleep_dir in _discover_sleep_dirs(
            silver_root, visit=visit, sleep_subdir=Path(sleep_subdir),
        ):
            audit = assess_subject_sleep_wear(
                sleep_dir, min_wear_fraction=min_wear_fraction, wear_window=wear_window,
            )
            if not audit.empty:
                audit_frames.append(audit.assign(subject=subject, visit=visit))
        audit = pd.concat(audit_frames, ignore_index=True) if audit_frames else pd.DataFrame(
            columns=["subject", "visit", "sleep_wear_valid", "sleep_wear_exclusion_reason"],
        )
        audit.to_csv(output_dir / f"sleep_{visit}_wear_qc.csv", index=False)
        from .nightly_sleep import select_sleep_nights, NIGHTLY_SLEEP_POLICY
        audit = audit.reindex(columns=list(dict.fromkeys([*audit.columns, 'guider_source', 'spt_start', 'spt_end'])))
        selected, choices = select_sleep_nights(audit)
        selected.to_csv(output_dir / f'sleep_{visit}_selected_nights.csv', index=False)
        choices.to_csv(output_dir / f'sleep_{visit}_selection_audit.csv', index=False)
        assumption_name = f"sleep_{visit}_assumptions.csv"
        sleep_assumption_summary(audit).to_csv(output_dir / assumption_name, index=False)
        metadata_path = output_dir / f"sleep_{visit}_aggregation.json"
        metadata = json.loads(metadata_path.read_text())
        metadata.update({
            'sleep_selection_policy': NIGHTLY_SLEEP_POLICY,
            "sleep_time_support_policies": sorted(audit.get(
                "sleep_time_support_policy", pd.Series(dtype=str)).dropna().astype(str).unique().tolist()),
            "assumption_audit": assumption_name,
            "assumption_scope": "Sleep summary estimates only; observed durations retained separately. "
                                "Raw labels, unknown-time evidence, wear, boundaries and cardiac windows are unchanged.",
        })
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return mean_path, median_path, mean_df, median_df


