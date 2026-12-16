from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from dare_wearables.common.time import parse_times, LOCAL_ZONE, resolve_duplicates, instant

from dare_wearables.aggregation.minimum_data import HR_COUNT_COLUMNS, apply_minimum_observations
from dare_wearables.aggregation.cardio_support import union_seconds


DEFAULT_SILVER_ROOT = Path("~/dare-data/silver").expanduser()
DEFAULT_RECRUITMENT_TRACKER = Path(
    "~/dare-data/recruitment_tracker/recruitment_tracker.xlsx"
).expanduser()
DEFAULT_VISIT = "T0"
DEFAULT_HR_SUBDIR = Path("Empatica") / "beliefppg"
DEFAULT_HR_FILENAME = "hr_belief.csv"
DEFAULT_SLEEP_WINDOWS_SUBDIR = Path("Empatica") / "hrv"
DEFAULT_SLEEP_WINDOWS_FILENAME = "hrv_sleep_windows_selected.csv"
DEFAULT_TIME_SHIFT_SECONDS = 2.0
DEFAULT_MIN_USABLE_MINUTES = 30.0
DEFAULT_MIN_COVERAGE_FRACTION = 0.5
DEFAULT_SAMPLE_INTERVAL_SECONDS = 2.0
SUPPORT_RULE = "hr_period_coverage_v1"
SUPPORT_COLUMNS = [
    f"hr_{period}_{field}_{statistic}"
    for period in ("day", "night")
    for field in ("usable_minutes", "coverage_fraction")
    for statistic in ("min", "median")
] + ["hr_n_rejected_days", "hr_n_rejected_nights", "hr_support_rule",
     "hr_support_min_usable_minutes", "hr_support_min_coverage_fraction", "hr_support_sample_seconds"]


def _discover_heart_rate_inputs(
    silver_root: Path,
    *,
    visit: str,
    hr_subdir: Path,
    hr_filename: str,
    sleep_windows_subdir: Path,
    sleep_windows_filename: str,
    sleep_windows_root: Path | None = None,
) -> list[tuple[str, Path, Path]]:
    hr_pattern = str(Path("*") / visit / hr_subdir / hr_filename)
    sleep_pattern = str(Path("*") / visit / sleep_windows_subdir / sleep_windows_filename)
    hr_files = {path.parents[3].name: path for path in silver_root.glob(hr_pattern)}
    window_root = sleep_windows_root if sleep_windows_root is not None else silver_root
    sleep_window_files = {path.parents[3].name: path for path in window_root.glob(sleep_pattern)}

    subjects = sorted(set(hr_files).intersection(sleep_window_files))
    return [(subject, hr_files[subject], sleep_window_files[subject]) for subject in subjects]


def _read_hr_file(path: Path, *, time_shift_seconds: float = DEFAULT_TIME_SHIFT_SECONDS) -> pd.DataFrame:
    hr_df = pd.read_csv(path, index_col=0)
    hr_df.index = pd.DatetimeIndex(parse_times(pd.Series(hr_df.index), role="HR output instants"))
    hr_df = hr_df.loc[hr_df.index.notna()].copy()
    hr_df.index = hr_df.index + pd.Timedelta(seconds=float(time_shift_seconds))
    if "hr" not in hr_df.columns:
        raise ValueError(f"Heart-rate file is missing required column 'hr': {path}")
    hr_df["hr"] = pd.to_numeric(hr_df["hr"], errors="coerce")
    hr_df["hr"] = hr_df["hr"].where(np.isfinite(hr_df["hr"]))
    # Repeated timestamps must not add coverage or weight the period median.
    resolved, audit = resolve_duplicates(hr_df, frequency=0.5)
    resolved.attrs["timestamp_quality"] = audit
    return resolved


def _read_sleep_windows(path: Path) -> pd.DataFrame:
    sleep_windows = pd.read_csv(path)
    required_columns = {"night_id", "spt_start", "spt_end"}
    missing = required_columns.difference(sleep_windows.columns)
    if missing:
        raise ValueError(f"Sleep-window file is missing required columns {sorted(missing)}: {path}")

    sleep_windows = sleep_windows.copy()
    sleep_windows["spt_start"] = parse_times(sleep_windows["spt_start"], naive_zone=LOCAL_ZONE, role="sleep window")
    sleep_windows["spt_end"] = parse_times(sleep_windows["spt_end"], naive_zone=LOCAL_ZONE, role="sleep window")
    sleep_windows = sleep_windows.dropna(subset=["spt_start", "spt_end"])
    sleep_windows = sleep_windows.loc[sleep_windows["spt_end"] > sleep_windows["spt_start"]]
    return sleep_windows.sort_values("spt_start").reset_index(drop=True)


def _read_recruitment_tracker(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    path = Path(path).expanduser()
    if not path.exists():
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Data Validation extension is not supported and will be removed",
            category=UserWarning,
            module="openpyxl",
        )
        return pd.read_excel(path, sheet_name="Recruitment", skiprows=1)


def _participant_as_int(subject: str) -> int | None:
    try:
        return int(str(subject))
    except ValueError:
        return None


def _start_date_from_tracker(
    recruitment_tracker: pd.DataFrame,
    *,
    subject: str,
    visit: str,
) -> pd.Timestamp | None:
    if recruitment_tracker.empty or "codice pseudo partecipante" not in recruitment_tracker.columns:
        return None

    subject_int = _participant_as_int(subject)
    if subject_int is None:
        return None

    date_column = f"Data {visit} reale"
    if date_column not in recruitment_tracker.columns:
        return None

    participant_ids = pd.to_numeric(
        recruitment_tracker["codice pseudo partecipante"],
        errors="coerce",
    )
    match = recruitment_tracker.loc[participant_ids == subject_int, date_column]
    if match.empty:
        return None

    start_date = pd.to_datetime(match.iloc[0], errors="coerce", dayfirst=True)
    if pd.isna(start_date):
        return None
    return start_date


def _filter_extreme_hr_values(values: pd.Series) -> pd.Series:
    hr_values = pd.to_numeric(values, errors="coerce")
    hr_values = hr_values.where(np.isfinite(hr_values) & hr_values.gt(0))
    valid_values = hr_values.dropna()
    if valid_values.empty:
        return hr_values

    median = valid_values.median()
    iqr = valid_values.quantile(0.75) - valid_values.quantile(0.25)
    threshold_lower = median - 3 * iqr
    threshold_upper = median + 3 * iqr
    outlier_mask = (
        hr_values.notna()
        & ((hr_values < threshold_lower) | (hr_values > threshold_upper))
    )
    return hr_values.mask(outlier_mask)


def _filtered_hr_median(values: pd.Series) -> float:
    filtered = _filter_extreme_hr_values(values)
    if filtered.dropna().empty:
        return np.nan
    return float(filtered.median())


def _validate_support_policy(min_usable_minutes, min_coverage_fraction, sample_interval_seconds):
    if not np.isfinite(min_usable_minutes) or min_usable_minutes < 0:
        raise ValueError("min_usable_minutes must be finite and nonnegative.")
    if not np.isfinite(min_coverage_fraction) or not 0 <= min_coverage_fraction <= 1:
        raise ValueError("min_coverage_fraction must be between zero and one.")
    if not np.isfinite(sample_interval_seconds) or sample_interval_seconds <= 0:
        raise ValueError("sample_interval_seconds must be finite and positive.")


def _hr_period_summary(values, start, end, *, min_usable_minutes, min_coverage_fraction,
                       sample_interval_seconds):
    """Use post-filter HR and fixed-width midpoint cells, clipped to the period.

    BeliefPPG returns two-second output intervals. Counting their union avoids
    filling gaps, inflating coverage from duplicates, or counting the model's
    overlapping PPG input windows as independently observed time.
    """
    filtered = _filter_extreme_hr_values(values).dropna()
    duration = (end - start).total_seconds()
    centers = filtered.index.as_unit("ns").asi8
    half_width = int(round(sample_interval_seconds * 1e9 / 2))
    left = np.maximum(centers - half_width, start.value)
    right = np.minimum(centers + half_width, end.value)
    positive = right > left
    seconds = union_seconds(pd.to_datetime(left[positive]), pd.to_datetime(right[positive]))
    minutes, fraction = seconds / 60, seconds / duration
    reasons = []
    if filtered.empty:
        reasons.append("no_usable_hr")
    if minutes + 1e-10 < min_usable_minutes:
        reasons.append("insufficient_minutes")
    if fraction + 1e-12 < min_coverage_fraction:
        reasons.append("insufficient_coverage")
    return dict(median_hr=float(filtered.median()) if not reasons else np.nan,
                usable_minutes=minutes, coverage_fraction=fraction, period_minutes=duration / 60,
                n_usable_estimates=len(filtered), support_status=";".join(reasons) or "eligible")


def _unavailable_period(reason):
    return {**dict.fromkeys(("median_hr", "usable_minutes", "coverage_fraction", "period_minutes",
                            "n_usable_estimates"), np.nan), "support_status": reason}


def _participant_support(nightly, subjects, *, min_usable_minutes, min_coverage_fraction,
                         sample_interval_seconds):
    out = pd.DataFrame(index=pd.Index(subjects, name="subject"))
    for period, metric in (("day", "median_hr_day"), ("night", "median_hr_night")):
        valid = nightly.loc[nightly[metric].notna()]
        for field in ("usable_minutes", "coverage_fraction"):
            source = f"hr_{period}_{field}"
            for statistic in ("min", "median"):
                target = source + "_" + statistic
                out[target] = (valid.groupby("subject")[source].agg(statistic)
                               if source in valid else np.nan)
        status = f"hr_{period}_support_status"
        rejected = (nightly[status].str.contains("no_usable_hr|insufficient_", regex=True)
                    if status in nightly else pd.Series(False, index=nightly.index))
        target = "hr_n_rejected_days" if period == "day" else "hr_n_rejected_nights"
        out[target] = rejected.groupby(nightly.subject).sum().reindex(out.index, fill_value=0).astype(int)
    out["hr_support_rule"] = SUPPORT_RULE
    out["hr_support_min_usable_minutes"] = min_usable_minutes
    out["hr_support_min_coverage_fraction"] = min_coverage_fraction
    out["hr_support_sample_seconds"] = sample_interval_seconds
    return out


def _daytime_period_status(
    previous_spt_start: pd.Timestamp,
    previous_spt_end: pd.Timestamp,
    spt_start: pd.Timestamp,
) -> str:
    """Require successive local noon-to-noon nights and a sub-24-hour gap.

    Selected night IDs are renumbered after selection, so adjacent IDs do not
    establish consecutive nights. Compare local dates rather than elapsed
    24-hour offsets so midnight and daylight-saving transitions keep the same
    night assignment.
    """
    previous_spt_start = instant(previous_spt_start, naive_zone=LOCAL_ZONE, role="night boundary")
    previous_spt_end = instant(previous_spt_end, naive_zone=LOCAL_ZONE, role="night boundary")
    spt_start = instant(spt_start, naive_zone=LOCAL_ZONE, role="night boundary")
    if spt_start <= previous_spt_end:
        return "nonpositive_interval"
    previous_night = (previous_spt_start.tz_convert(LOCAL_ZONE).tz_localize(None) - pd.Timedelta(hours=12)).date()
    current_night = (spt_start.tz_convert(LOCAL_ZONE).tz_localize(None) - pd.Timedelta(hours=12)).date()
    if (current_night - previous_night).days != 1:
        return "nonconsecutive_nights"
    if spt_start - previous_spt_end >= pd.Timedelta(hours=24):
        return "interval_at_least_24h"
    return "eligible"


def aggregate_participant_heart_rate(
    subject: str,
    visit: str,
    hr_file: Path,
    sleep_windows_file: Path,
    *,
    recruitment_tracker: pd.DataFrame,
    time_shift_seconds: float = DEFAULT_TIME_SHIFT_SECONDS,
    min_usable_minutes: float = DEFAULT_MIN_USABLE_MINUTES,
    min_coverage_fraction: float = DEFAULT_MIN_COVERAGE_FRACTION,
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
) -> pd.DataFrame:
    _validate_support_policy(min_usable_minutes, min_coverage_fraction, sample_interval_seconds)
    policy = dict(min_usable_minutes=min_usable_minutes, min_coverage_fraction=min_coverage_fraction,
                  sample_interval_seconds=sample_interval_seconds)
    hr_df = _read_hr_file(hr_file, time_shift_seconds=time_shift_seconds)
    start_date = _start_date_from_tracker(
        recruitment_tracker,
        subject=subject,
        visit=visit,
    )
    bounds_path = hr_file.parent / "recording_window.json"
    if bounds_path.is_file():
        from dare_wearables.wrist.data_io.recording_window import WINDOW_POLICY, tracker_midnight
        bounds = json.loads(bounds_path.read_text())
        if bounds.get("policy") != WINDOW_POLICY:
            raise ValueError("Unknown HR recording-window policy; regenerate this recording.")
        if start_date is not None and pd.Timestamp(bounds["tracker_midnight"]) != tracker_midnight(recruitment_tracker, subject, visit):
            raise ValueError("HR tracker date changed; regenerate this recording.")
        left, right = pd.Timestamp(bounds["start"]), pd.Timestamp(bounds["end"])
        if right-left != pd.Timedelta(hours=168):
            raise ValueError("Invalid HR recording window.")
        hr_df = hr_df.loc[(hr_df.index >= left) & (hr_df.index < right)].copy()
    elif start_date is not None:
        raise ValueError("Tracker-bounded HR requires the ACC-derived recording_window.json; regenerate HR first.")
    sleep_windows = _read_sleep_windows(sleep_windows_file)

    rows: list[dict[str, object]] = []
    for i, row in sleep_windows.iterrows():
        spt_start = row["spt_start"]
        spt_end = row["spt_end"]
        night_mask = (hr_df.index >= spt_start) & (hr_df.index < spt_end)
        night_support = _hr_period_summary(hr_df.loc[night_mask, "hr"], spt_start, spt_end, **policy)
        median_hr_night = night_support["median_hr"]

        if i == 0:
            day_start = pd.NaT
            day_end = pd.NaT
            day_period_status = "no_previous_night"
            median_hr_day = np.nan
            day_support = _unavailable_period(day_period_status)
        else:
            day_start = sleep_windows.loc[i - 1, "spt_end"]
            day_end = spt_start
            day_period_status = _daytime_period_status(
                sleep_windows.loc[i - 1, "spt_start"], day_start, day_end,
            )
            median_hr_day = np.nan
            day_support = _unavailable_period(day_period_status)
            if day_period_status == "eligible":
                day_mask = (hr_df.index >= day_start) & (hr_df.index < day_end)
                day_support = _hr_period_summary(hr_df.loc[day_mask, "hr"], day_start, day_end, **policy)
                median_hr_day = day_support["median_hr"]

        if pd.notna(median_hr_day) and median_hr_day > 0 and pd.notna(median_hr_night):
            hr_dip_pct = ((median_hr_day - median_hr_night) / median_hr_day) * 100
        else:
            hr_dip_pct = np.nan

        rows.append(
            {
                "subject": str(subject),
                "visit": str(visit),
                "night_id": row["night_id"],
                "day_start": day_start,
                "day_end": day_end,
                "day_period_status": day_period_status,
                "spt_start": spt_start,
                "spt_end": spt_end,
                "median_hr_day": median_hr_day,
                "median_hr_night": median_hr_night,
                "hr_dip_pct": hr_dip_pct,
                **{f"hr_day_{key}": value for key, value in day_support.items() if key != "median_hr"},
                **{f"hr_night_{key}": value for key, value in night_support.items() if key != "median_hr"},
                "hr_support_rule": SUPPORT_RULE,
                "hr_support_min_usable_minutes": min_usable_minutes,
                "hr_support_min_coverage_fraction": min_coverage_fraction,
                "hr_support_sample_seconds": sample_interval_seconds,
            }
        )

    result = pd.DataFrame(rows)
    result.attrs["timestamp_quality"] = hr_df.attrs.get("timestamp_quality", {})
    return result


def aggregate_heart_rate(
    silver_root: str | Path = DEFAULT_SILVER_ROOT,
    *,
    recruitment_tracker_path: str | Path | None = DEFAULT_RECRUITMENT_TRACKER,
    visit: str = DEFAULT_VISIT,
    hr_subdir: str | Path = DEFAULT_HR_SUBDIR,
    hr_filename: str = DEFAULT_HR_FILENAME,
    sleep_windows_subdir: str | Path = DEFAULT_SLEEP_WINDOWS_SUBDIR,
    sleep_windows_filename: str = DEFAULT_SLEEP_WINDOWS_FILENAME,
    sleep_windows_root: str | Path | None = None,
    time_shift_seconds: float = DEFAULT_TIME_SHIFT_SECONDS,
    min_usable_minutes: float = DEFAULT_MIN_USABLE_MINUTES,
    min_coverage_fraction: float = DEFAULT_MIN_COVERAGE_FRACTION,
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_support_policy(min_usable_minutes, min_coverage_fraction, sample_interval_seconds)
    silver_root = Path(silver_root).expanduser()
    recruitment_tracker = _read_recruitment_tracker(recruitment_tracker_path)

    nightly_frames: list[pd.DataFrame] = []
    time_audits = []
    for subject, hr_file, sleep_windows_file in _discover_heart_rate_inputs(
        silver_root,
        visit=visit,
        hr_subdir=Path(hr_subdir),
        hr_filename=hr_filename,
        sleep_windows_subdir=Path(sleep_windows_subdir),
        sleep_windows_filename=sleep_windows_filename,
        sleep_windows_root=Path(sleep_windows_root).expanduser() if sleep_windows_root is not None else None,
    ):
        nightly_df = aggregate_participant_heart_rate(
            subject,
            visit,
            hr_file,
            sleep_windows_file,
            recruitment_tracker=recruitment_tracker,
            time_shift_seconds=time_shift_seconds,
            min_usable_minutes=min_usable_minutes,
            min_coverage_fraction=min_coverage_fraction,
            sample_interval_seconds=sample_interval_seconds,
        )
        if not nightly_df.empty:
            time_audits.append({"subject": subject, "source": str(hr_file),
                                **nightly_df.attrs.get("timestamp_quality", {})})
            nightly_frames.append(nightly_df)

    nightly_all = pd.concat(nightly_frames, ignore_index=True) if nightly_frames else pd.DataFrame()
    nightly_all.attrs["timestamp_quality"] = time_audits
    if nightly_all.empty:
        subject_level = pd.DataFrame(
            columns=["subject", "visit", *HR_COUNT_COLUMNS, *HR_COUNT_COLUMNS.values(), *SUPPORT_COLUMNS]
        )
        return subject_level, nightly_all

    nightly_median = (
        nightly_all.groupby(["subject", "night_id"], sort=True)
        .median(numeric_only=True)
        .reset_index()
    )
    subject_level = (
        nightly_median.groupby("subject", sort=True)[
            ["median_hr_day", "median_hr_night", "hr_dip_pct"]
        ]
        .median()
        .reset_index()
    )
    subject_level.insert(1, "visit", str(visit))
    # Count only nonmissing estimates, once per night_id. Daytime HR can have
    # fewer observations than nocturnal HR; the first sleep window has no
    # preceding daytime estimate. Dipping needs paired day and night data.
    counts = nightly_median.groupby("subject")[list(HR_COUNT_COLUMNS)].count()
    for metric, count_column in HR_COUNT_COLUMNS.items():
        subject_level[count_column] = subject_level["subject"].map(counts[metric]).astype(int)
    # Summaries describe contributing periods; rejection counts and the nightly
    # audit retain evidence for periods excluded before the three-period gate.
    support_nights = nightly_all.drop_duplicates(["subject", "night_id"])
    support = _participant_support(support_nights, subject_level.subject,
                                   min_usable_minutes=min_usable_minutes,
                                   min_coverage_fraction=min_coverage_fraction,
                                   sample_interval_seconds=sample_interval_seconds)
    subject_level = subject_level.merge(support, on="subject", how="left", validate="one_to_one")
    return apply_minimum_observations(subject_level), nightly_all


def write_heart_rate_exports(
    silver_root: str | Path = DEFAULT_SILVER_ROOT,
    *,
    recruitment_tracker_path: str | Path | None = DEFAULT_RECRUITMENT_TRACKER,
    visit: str = DEFAULT_VISIT,
    output_dir: str | Path | None = None,
    hr_subdir: str | Path = DEFAULT_HR_SUBDIR,
    hr_filename: str = DEFAULT_HR_FILENAME,
    sleep_windows_subdir: str | Path = DEFAULT_SLEEP_WINDOWS_SUBDIR,
    sleep_windows_filename: str = DEFAULT_SLEEP_WINDOWS_FILENAME,
    sleep_windows_root: str | Path | None = None,
    time_shift_seconds: float = DEFAULT_TIME_SHIFT_SECONDS,
    min_usable_minutes: float = DEFAULT_MIN_USABLE_MINUTES,
    min_coverage_fraction: float = DEFAULT_MIN_COVERAGE_FRACTION,
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
) -> tuple[Path, pd.DataFrame]:
    silver_root = Path(silver_root).expanduser()
    output_dir = Path(output_dir).expanduser() if output_dir is not None else silver_root / "aggregation"
    output_dir.mkdir(parents=True, exist_ok=True)

    subject_df, nightly = aggregate_heart_rate(
        silver_root,
        recruitment_tracker_path=recruitment_tracker_path,
        visit=visit,
        hr_subdir=hr_subdir,
        hr_filename=hr_filename,
        sleep_windows_subdir=sleep_windows_subdir,
        sleep_windows_filename=sleep_windows_filename,
        sleep_windows_root=sleep_windows_root,
        time_shift_seconds=time_shift_seconds,
        min_usable_minutes=min_usable_minutes,
        min_coverage_fraction=min_coverage_fraction,
        sample_interval_seconds=sample_interval_seconds,
    )
    output_path = output_dir / f"beliefppg_hr_{visit}_median.csv"
    subject_df.to_csv(output_path, index=False)
    nightly.to_csv(output_dir / f"beliefppg_hr_{visit}_support_nightly.csv", index=False)
    (output_dir / f"beliefppg_hr_{visit}_aggregation.json").write_text(json.dumps({
        "support_rule": SUPPORT_RULE, "min_usable_minutes": min_usable_minutes,
        "min_coverage_fraction": min_coverage_fraction, "sample_interval_seconds": sample_interval_seconds,
        "coverage": "union of post-filter, midpoint-centered output cells clipped to each full period",
        "minimum_valid_periods": 3, "dip": "both day and night must independently pass support",
        "threshold_status": "provisional study criteria", "silver_root": str(silver_root.resolve()),
        "timestamp_quality": nightly.attrs.get("timestamp_quality", []),
        "sleep_windows_root": str(Path(sleep_windows_root).expanduser().resolve()) if sleep_windows_root is not None else str(silver_root.resolve()),
    }, indent=2, default=str) + "\n")
    return output_path, subject_df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate T0 BeliefPPG heart-rate silver-layer outputs.")
    parser.add_argument("--sleep-windows-root", default=None,
                        help="Separate HRV root containing selected sleep windows; defaults to --silver-root.")
    parser.add_argument(
        "--silver-root",
        default=str(DEFAULT_SILVER_ROOT),
        help="Root folder containing silver/<subject>/<visit>/Empatica/beliefppg outputs.",
    )
    parser.add_argument(
        "--recruitment-tracker",
        default=str(DEFAULT_RECRUITMENT_TRACKER),
        help="Recruitment tracker Excel file used to trim each recording to the visit's 7-day window.",
    )
    parser.add_argument(
        "--visit",
        default=DEFAULT_VISIT,
        help="Visit to aggregate. Defaults to T0.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Folder for aggregate CSV exports. Defaults to <silver-root>/aggregation.",
    )
    parser.add_argument(
        "--hr-subdir",
        default=str(DEFAULT_HR_SUBDIR),
        help="Path under each subject/visit folder containing hr_belief.csv.",
    )
    parser.add_argument(
        "--sleep-windows-subdir",
        default=str(DEFAULT_SLEEP_WINDOWS_SUBDIR),
        help="Path under each subject/visit folder containing selected sleep windows.",
    )
    parser.add_argument(
        "--time-shift-seconds",
        type=float,
        default=DEFAULT_TIME_SHIFT_SECONDS,
        help="Seconds added to BeliefPPG timestamps before segmentation. Defaults to 2.",
    )
    parser.add_argument("--min-usable-minutes", type=float, default=DEFAULT_MIN_USABLE_MINUTES,
                        help="Minimum post-filter observed HR minutes in each day/night (default 30).")
    parser.add_argument("--min-coverage-fraction", type=float, default=DEFAULT_MIN_COVERAGE_FRACTION,
                        help="Minimum fraction of the full HR period observed (default 0.5).")
    parser.add_argument("--sample-interval-seconds", type=float, default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
                        help="Duration represented by one HR output, independent of gaps (default 2 seconds).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_path, subject_df = write_heart_rate_exports(
        args.silver_root,
        recruitment_tracker_path=args.recruitment_tracker,
        visit=args.visit,
        output_dir=args.output_dir,
        hr_subdir=args.hr_subdir,
        sleep_windows_subdir=args.sleep_windows_subdir,
        sleep_windows_root=args.sleep_windows_root,
        time_shift_seconds=args.time_shift_seconds,
        min_usable_minutes=args.min_usable_minutes,
        min_coverage_fraction=args.min_coverage_fraction,
        sample_interval_seconds=args.sample_interval_seconds,
    )
    print(f"Wrote BeliefPPG heart-rate aggregation: {output_path} ({len(subject_df)} subjects)")


if __name__ == "__main__":
    main()
