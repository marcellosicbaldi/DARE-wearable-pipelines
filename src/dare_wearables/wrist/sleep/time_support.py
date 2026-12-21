"""Bounded missing-time policy for sleep summaries, never signal imputation."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dare_wearables.common.time import utc_index

SLEEP_TIME_SUPPORT_POLICY = "sleep-bounded-unknown-v3"


@dataclass(frozen=True)
class SleepMissingTimeOptions:
    # Explicit study settings, not a claimed validated clinical standard.
    max_seconds: float = 180.
    # No percentage cutoff in the current study policy. Explicit legacy caps
    # remain readable for deliberate historical reproductions.
    max_fraction: float | None = None

    def __post_init__(self):
        if (isinstance(self.max_seconds, bool) or not np.isfinite(self.max_seconds) or self.max_seconds < 0
                or (self.max_fraction is not None and (
                    isinstance(self.max_fraction, bool) or not np.isfinite(self.max_fraction)
                    or not 0 <= self.max_fraction <= 1))):
            raise ValueError("Missing-time limits require finite nonnegative seconds and an optional fraction in [0, 1].")

    @classmethod
    def from_mapping(cls, value=None):
        return value if isinstance(value, cls) else cls(**(value or {}))


def _union(intervals):
    result = []
    for left, right in sorted(intervals):
        if right <= left:
            continue
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], right))
        else:
            result.append((left, right))
    return result


def _intervals(frame):
    if frame is None or frame.empty:
        return []
    start, end = utc_index(frame.start, role="sleep support"), utc_index(frame.end, role="sleep support")
    if (end <= start).any():
        raise ValueError("Sleep support intervals require end > start.")
    return list(zip(start, end))


def _clip(intervals, left, right):
    return _union((max(a, left), min(b, right)) for a, b in intervals if a < right and b > left)


def _subtract(intervals, missing):
    result = []
    for left, right in intervals:
        cursor = left
        for a, b in missing:
            if b <= cursor or a >= right:
                continue
            if a > cursor:
                result.append((cursor, min(a, right)))
            cursor = max(cursor, b)
            if cursor >= right:
                break
        if cursor < right:
            result.append((cursor, right))
    return result


def _duration(intervals):
    return sum((right.value-left.value for left, right in intervals), 0)


def include_invalid_acceleration(unknown, calibrated, *, ts_col="time",
                                 columns=("x_cal", "y_cal", "z_cal")):
    """Add whole unknown angle epochs without filling calibrated observations.

    The angle builder marks a 5-second bin unknown if any native sample lacks a
    finite calibrated axis. Include the same support in sleep summaries/wear QC.
    Raw acquisition gaps retain their existing audit when all axes are finite.
    """
    from .angle_utils import finite_acceleration
    bad = calibrated.filter(~finite_acceleration(columns)).get_column(ts_col)
    if bad.is_empty():
        return unknown
    starts = utc_index(bad.to_list(), role="invalid calibrated acceleration").floor("5s").unique().sort_values()
    intervals = [(start, start + pd.Timedelta(seconds=5)) for start in starts]
    result = pd.DataFrame([
        {"start": left, "end": right, "reason": "unobserved_acquisition_or_invalid_calibrated_angle"}
        for left, right in _union([*_intervals(unknown), *intervals])
    ], columns=["start", "end", "reason"])
    result.attrs["invalid_calibrated_samples"] = len(bad)
    return result


def apply_sleep_time_support(table, unknown, *, sleep_bouts=None, scored_epochs=None, options=None):
    """Keep bounded partial estimates; exclude missing seconds from sleep/wake.

    VH2015 uses its assigned native SIB bouts. SleepNet uses scored labels,
    including missing/unreturned model support in the missing-time union.
    Larger gaps still mask gap-sensitive metrics. Duration bounds and the full
    missing-time audit remain available regardless of that mask.
    """
    options = SleepMissingTimeOptions.from_mapping(options)
    result = table.copy()
    unknown_intervals = _union(_intervals(unknown))
    for name, value in {
        "sleep_time_support_policy": SLEEP_TIME_SUPPORT_POLICY,
        "sleep_missing_max_seconds": options.max_seconds, "sleep_missing_max_fraction": options.max_fraction,
        "sleep_missing_fraction_limit_enabled": options.max_fraction is not None,
        "unknown_time_seconds": 0., "unknown_time_fraction": 0., "observed_time_seconds": np.nan,
        "unknown_time_max_gap_seconds": 0., "unknown_time_n_intervals": 0,
        "time_support_status": "no_spt", "sleep_gap_metrics_available": False,
    }.items():
        result[name] = value
    for name in ("observed_tst", "observed_wake", "TST_lower_bound", "TST_upper_bound", "WASO_lower_bound", "WASO_upper_bound"):
        result[name] = pd.Series(pd.NaT, index=result.index, dtype="timedelta64[ns]")
    for label, row in result.iterrows():
        if pd.isna(row.get("spt_start")) or pd.isna(row.get("spt_end")):
            continue
        left, right = utc_index([row.spt_start, row.spt_end], role="sleep window")
        if right <= left:
            raise ValueError("Sleep window requires end > start.")
        missing = _clip(unknown_intervals, left, right)
        epochs = None
        if scored_epochs is not None:
            epochs = scored_epochs.loc[(scored_epochs.start < right) & (scored_epochs.end > left)].sort_values("start")
            intervals = _intervals(epochs)
            if any(b > c for (a, b), (c, d) in zip(intervals, intervals[1:])):
                raise ValueError("Overlapping scored epochs cannot establish sleep support.")
            scored = _clip(_intervals(epochs.loc[epochs.raw_label.notna()]), left, right)
            missing = _union([*missing, *_subtract([(left, right)], scored)])
        ns = _duration(missing)
        window_ns = right.value-left.value
        seconds, fraction = ns/1e9, ns/window_ns
        tolerated = seconds <= options.max_seconds and (
            options.max_fraction is None or fraction <= options.max_fraction)
        result.loc[label, ["unknown_time_seconds", "unknown_time_fraction", "observed_time_seconds",
                           "unknown_time_max_gap_seconds", "unknown_time_n_intervals"]] = [
            seconds, fraction, (window_ns-ns)/1e9, max((b.value-a.value for a, b in missing), default=0)/1e9, len(missing)]
        result.loc[label, "time_support_status"] = "observed" if not ns else "tolerated_unknown_time" if tolerated else "incomplete_unknown_time"
        result.loc[label, "sleep_gap_metrics_available"] = tolerated
        if not ns:
            # Preserve established values exactly on fully observed nights.
            for name in ("TST", "WASO"):
                if name in row and pd.notna(row[name]):
                    result.loc[label, name+"_lower_bound"] = row[name]
                    result.loc[label, name+"_upper_bound"] = row[name]
                    result.loc[label, "observed_tst" if name == "TST" else "observed_wake"] = row[name]
            continue
        if epochs is None:
            if sleep_bouts is None:
                raise ValueError("Recomputing partial VH2015 metrics requires assigned sleep bouts.")
            bouts = sleep_bouts.loc[sleep_bouts.night_id.eq(row.night_id)]
            if "guider_source" in bouts and "guider_source" in row:
                bouts = bouts.loc[bouts.guider_source.eq(row.guider_source)]
            sleep = _clip(_intervals(bouts), left, right)
            if not sleep:
                raise ValueError("A saved SPT without assigned sleep bouts cannot be refreshed.")
            wake = _subtract([(left, right)], sleep)
            wake_ns = [_duration(_subtract([interval], missing)) for interval in wake]
            awakenings = sum(value > 0 for value in wake_ns)
        else:
            sleep = _clip(_intervals(epochs.loc[epochs.raw_label.gt(0).fillna(False)]), left, right)
            wake = _clip(_intervals(epochs.loc[epochs.raw_label.eq(0).fillna(False)]), left, right)
            wake_ns = [_duration(_subtract([interval], missing)) for interval in wake]
            asleep = epochs.raw_label.gt(0).fillna(False)
            continuous = epochs.start.eq(epochs.end.shift())
            transitions = epochs.loc[epochs.raw_label.eq(0).fillna(False) & continuous & asleep.shift(fill_value=False), "start"]
            awakenings = sum(not any(a <= t < b for a, b in missing) for t in transitions)
        sleep_ns = [_duration(_subtract([interval], missing)) for interval in sleep]
        tst_ns, waso_ns = sum(sleep_ns), sum(wake_ns)
        tst, waso = pd.Timedelta(tst_ns, unit="ns"), pd.Timedelta(waso_ns, unit="ns")
        for name, value in {"TST": tst, "observed_tst": tst, "observed_wake": waso,
                            "TST_lower_bound": tst, "TST_upper_bound": pd.Timedelta(min(window_ns, tst_ns+ns), unit="ns"),
                            "WASO_lower_bound": waso, "WASO_upper_bound": pd.Timedelta(min(window_ns, waso_ns+ns), unit="ns"),
                            "longest_bout": pd.Timedelta(max(sleep_ns, default=0), unit="ns")}.items():
            result.loc[label, name] = value
        if "prediction_coverage_fraction" in result:
            result.loc[label, "prediction_coverage_fraction"] = 1-fraction
            result.loc[label, "unscored_dur_in_spt"] = pd.Timedelta(ns, unit="ns")
            result.loc[label, "sleep_metrics_complete"] = False
            result.loc[label, "sleep_metrics_status"] = "tolerated_unknown_time" if tolerated else "incomplete_unknown_time"
        if tolerated:
            for name, value in {"WASO": waso, "max_wake_gap": pd.Timedelta(max(wake_ns, default=0), unit="ns"),
                                "n_awakenings": awakenings, "sleep_efficiency": tst_ns/window_ns,
                                "awakenings_per_hour_spt": awakenings/(window_ns/3.6e12),
                                "fragmentation_awakenings_per_hour_tst": awakenings/(tst_ns/3.6e12) if tst_ns else np.nan}.items():
                result.loc[label, name] = value
            if "sleep_efficiency_scored" in result:
                result.loc[label, "sleep_efficiency_scored"] = tst_ns/(window_ns-ns) if window_ns > ns else np.nan
        else:
            for name in ("WASO", "max_wake_gap"):
                if name in result:
                    result.loc[label, name] = pd.NaT
            for name in ("n_awakenings", "sleep_efficiency", "sleep_efficiency_scored", "awakenings_per_hour_spt", "fragmentation_awakenings_per_hour_tst"):
                if name in result:
                    result.loc[label, name] = np.nan
    return result
