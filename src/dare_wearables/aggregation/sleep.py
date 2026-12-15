from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


DEFAULT_VISIT = "T0"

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
    text = series.astype("string").str.strip()
    parts = text.str.extract(_CLOCK_RE)
    hour = pd.to_numeric(parts["hour"], errors="coerce")
    minute = pd.to_numeric(parts["minute"], errors="coerce")
    second = pd.to_numeric(parts["second"], errors="coerce").fillna(0)
    fraction = parts["fraction"].fillna("")
    fractional_seconds = pd.to_numeric("0." + fraction, errors="coerce").fillna(0)

    valid = hour.between(0, 23) & minute.between(0, 59) & second.between(0, 59)
    seconds = hour * 60 * 60 + minute * 60 + second + fractional_seconds
    return seconds.where(valid)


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
    text = series.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        missing = parsed.isna() & text.notna()
        if not missing.any():
            break
        parsed.loc[missing] = pd.to_datetime(text.loc[missing], format=fmt, errors="coerce")
    return parsed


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
    return columns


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
    min_wear_fraction: float = 0.85,
    wear_window: WearWindow = "guider",
) -> pd.DataFrame:
    """Assess candidate nights using observed coverage minus unioned nonwear.

    Report both denominators. Guider coverage avoids retaining a short SPT
    fragment after nonwear has removed most of the intended sleep window.
    Time outside the saved recording span supplies no wear evidence.
    """
    _validate_wear_rule(min_wear_fraction, wear_window)
    required = {"guider_start", "guider_end", "spt_start", "spt_end"}
    if missing := required.difference(sleep_df):
        raise ValueError(f"Sleep wear QC requires columns: {sorted(missing)}")
    if not {"start", "end"}.issubset(nonwear_df):
        raise ValueError("Sleep wear QC requires nonwear start/end columns; unknown nonwear is not zero.")
    recording_start, recording_end = pd.Timestamp(recording_start), pd.Timestamp(recording_end)
    if pd.isna(recording_start) or pd.isna(recording_end) or recording_end <= recording_start:
        raise ValueError("Sleep wear QC requires a valid recording start/end span.")

    intervals = []
    for row in nonwear_df.itertuples(index=False):
        start, end = pd.Timestamp(row.start), pd.Timestamp(row.end)
        if pd.isna(start) or pd.isna(end) or end <= start:
            raise ValueError("Sleep wear QC found an invalid nonwear interval.")
        intervals.append((start, end))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))

    out = sleep_df.copy()
    for window in ("guider", "spt"):
        fractions, nonwear_minutes, unobserved_minutes = [], [], []
        for row in out.itertuples(index=False):
            start = pd.to_datetime(getattr(row, f"{window}_start"), errors="coerce")
            end = pd.to_datetime(getattr(row, f"{window}_end"), errors="coerce")
            if pd.isna(start) or pd.isna(end) or end <= start:
                fractions.append(np.nan)
                nonwear_minutes.append(np.nan)
                unobserved_minutes.append(np.nan)
                continue
            duration_s = (end - start).total_seconds()
            observed_start, observed_end = max(start, recording_start), min(end, recording_end)
            observed_s = max(0.0, (observed_end - observed_start).total_seconds())
            nonwear_s = sum(
                max(0.0, (min(nw_end, observed_end) - max(nw_start, observed_start)).total_seconds())
                for nw_start, nw_end in merged
            ) if observed_s else 0.0
            fractions.append(max(0.0, min(1.0, (observed_s - nonwear_s) / duration_s)))
            nonwear_minutes.append(nonwear_s / 60.0)
            unobserved_minutes.append((duration_s - observed_s) / 60.0)
        out[f"{window}_wear_fraction"] = fractions
        out[f"{window}_nonwear_minutes"] = nonwear_minutes
        out[f"{window}_unobserved_minutes"] = unobserved_minutes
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
    recording_end = pd.Timestamp(info.iloc[0]["end_time"])
    # The final sample supplies support through one sampling period after its timestamp.
    if "accel_freq_hz" in info:
        frequency = pd.to_numeric(info.iloc[0]["accel_freq_hz"], errors="coerce")
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError(f"{info_path}: invalid accel_freq_hz for recording coverage.")
        recording_end += pd.Timedelta(seconds=1 / frequency)
    return assess_sleep_wear(
        candidates, pd.read_csv(nonwear_path),
        recording_start=pd.Timestamp(info.iloc[0]["start_time"]), recording_end=recording_end,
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
    return mean_path, median_path, mean_df, median_df


