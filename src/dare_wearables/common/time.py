"""Acquisition instants for signals; Rome wall time only for calendar semantics.

Naive signal clocks cannot establish absolute timing. No DST inference, silent
shift, averaging of conflicting samples, or interpolation is performed here.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

TIME_POLICY = "utc-acquisition-v1"
LOCAL_ZONE = "Europe/Rome"


class UncertainTimeError(ValueError):
    """Source metadata cannot establish an unambiguous acquisition instant."""


def utc_index(values, *, role="signal") -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(values)
    if len(index) == 0:
        return pd.DatetimeIndex([], tz="UTC", name=index.name)
    if index.tz is None:
        raise UncertainTimeError(
            f"{role}: naive signal timestamps have no established UTC basis. "
            "Reconstruct from raw acquisition metadata; localization is not a repair."
        )
    index = index.tz_convert("UTC").as_unit("ns")
    if index.hasnans:
        raise UncertainTimeError(f"{role}: unknown timestamp instants.")
    return index


def validate_signal(frame: pd.DataFrame, *, role="signal") -> pd.DataFrame:
    result = frame.copy(deep=False)
    result.index = utc_index(frame.index, role=role)
    if result.index.has_duplicates or not result.index.is_monotonic_increasing:
        raise UncertainTimeError(f"{role}: ingestion must resolve duplicate/backward timestamps with provenance.")
    return result


def read_signal_parquet(path: str | Path, **kwargs) -> pd.DataFrame:
    return validate_signal(pd.read_parquet(path, **kwargs), role=str(path))


def instant(value, *, naive_zone=None, role="timestamp"):
    value = pd.Timestamp(value)
    if pd.isna(value):
        return pd.NaT
    if value.tz is None:
        if naive_zone is None:
            raise UncertainTimeError(f"{role}: timezone/offset evidence is required.")
        try:
            value = value.tz_localize(naive_zone, ambiguous="raise", nonexistent="raise")
        except Exception as error:
            raise UncertainTimeError(
                f"{role}: {value} is ambiguous or nonexistent in {naive_zone}; "
                "an explicit offset or acquisition anchor is required."
            ) from error
    return value.tz_convert("UTC")


def parse_times(values, *, naive_zone=None, role="timestamp", errors="raise") -> pd.Series:
    """Parse mixed-offset CSV values without ever stripping their offsets."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    result, unknown = [], []
    for label, value in series.items():
        try:
            result.append(instant(value, naive_zone=naive_zone, role=role))
        except (ValueError, TypeError) as error:
            if errors != "coerce":
                raise
            result.append(pd.NaT)
            unknown.append({"row": str(label), "reason": str(error)})
    out = pd.Series(pd.to_datetime(result, utc=True), index=series.index, name=series.name)
    out.attrs["unknown_time"] = unknown
    return out


def acquisition_index(start_us: int, frequency: float, count: int) -> pd.DatetimeIndex:
    """Integer anchor plus native sample offsets; avoid epoch-sized float steps."""
    if not np.isfinite(frequency) or frequency <= 0 or count < 0:
        raise ValueError("Invalid acquisition frequency or sample count.")
    offsets = np.rint(np.arange(count, dtype=np.float64) * (1e9 / frequency)).astype(np.int64)
    return pd.to_datetime(np.int64(start_us) * 1000 + offsets, utc=True)


def local_labels(values, *, border_hours=0., zone=LOCAL_ZONE):
    index = utc_index(values).tz_convert(zone)
    # Naive wall time is temporary and used exclusively for calendar labels.
    wall = index.tz_localize(None) - pd.Timedelta(hours=border_hours)
    return wall.date


def local_day_bounds(date, *, border_hours=0., zone=LOCAL_ZONE):
    day = pd.Timestamp(date).date()
    start = pd.Timestamp(day) + pd.Timedelta(hours=border_hours)
    end = pd.Timestamp(day + timedelta(days=1)) + pd.Timedelta(hours=border_hours)
    return (instant(start, naive_zone=zone, role="calendar boundary"),
            instant(end, naive_zone=zone, role="calendar boundary"))


def wall_time(date, hour, *, day_offset=0, zone=LOCAL_ZONE):
    day = pd.Timestamp(date).date() + timedelta(days=day_offset)
    return instant(pd.Timestamp(day) + pd.Timedelta(hours=hour), naive_zone=zone,
                   role="calendar clock time")


def resolve_duplicates(frame: pd.DataFrame, *, frequency: float, source_ledger=()):
    """Collapse exact repeats; exclude all conflicting candidates as unknown.

    Sorting is permitted only after the caller has established UTC acquisition
    anchors for each source record. The original source order and anchors remain
    in source_ledger; a backward arrival is counted rather than hidden.
    """
    index = utc_index(frame.index)
    result = frame.copy(deep=False)
    result.index = index
    backwards = int(np.count_nonzero(np.diff(index.asi8) < 0))
    duplicate = index.duplicated(keep=False)
    collapsed, conflicts, intervals = 0, 0, []
    remove = np.zeros(len(frame), dtype=bool)
    positions = np.flatnonzero(duplicate)
    if len(positions):
        groups = pd.Series(positions, index=index[positions]).groupby(level=0, sort=False)
        period = pd.Timedelta(seconds=1 / frequency)
        for timestamp, group in groups:
            locs = group.to_numpy()
            observations = frame.iloc[locs]
            if len(observations.drop_duplicates()) == 1:
                remove[locs[1:]] = True
                collapsed += len(locs) - 1
            else:
                remove[locs] = True
                conflicts += len(locs)
                sources = [entry for entry in source_ledger
                           if pd.Timestamp(entry["start"]) <= timestamp <= pd.Timestamp(entry["last"])]
                intervals.append({"start": timestamp, "end": timestamp + period,
                                  "reason": "unresolved_conflicting_observations",
                                  "candidate_count": len(locs), "sources": sources})
    result = result.iloc[np.flatnonzero(~remove)].sort_index(kind="stable")
    audit = {"time_policy": TIME_POLICY, "identical_rows_collapsed": collapsed,
             "conflicting_rows_excluded": conflicts, "backward_source_arrivals": backwards,
             "unknown_intervals": intervals}
    return validate_signal(result), audit


def exclude_phase_overlaps(chunks, ledger):
    """Exclude overlapping raw supports with incompatible acquisition grids.

    Equal timestamp grids continue to per-observation duplicate classification.
    Different phases/rates do not establish which observation sequence is valid.
    """
    intervals = []
    ordered = sorted(range(len(chunks)), key=lambda i: chunks[i].index[0])
    for position, left_id in enumerate(ordered):
        left = chunks[left_id]
        left_stop = left.index[-1] + pd.Timedelta(seconds=1/ledger[left_id]["native_frequency"])
        for right_id in ordered[position+1:]:
            right = chunks[right_id]
            if right.index[0] >= left_stop:
                break
            if right.index[0] > left.index[-1]:
                # Adjacent acquisition sequences may have sub-period anchor
                # quantization differences; no observed instants overlap here.
                continue
            start = max(left.index[0], right.index[0])
            stop = min(left_stop, right.index[-1] + pd.Timedelta(
                seconds=1/ledger[right_id]["native_frequency"]))
            aa = left.index[(left.index >= start) & (left.index < stop)]
            bb = right.index[(right.index >= start) & (right.index < stop)]
            if not aa.equals(bb):
                intervals.append({"start": start, "end": stop,
                                  "reason": "unresolved_overlapping_acquisition_grids",
                                  "sources": [ledger[left_id], ledger[right_id]]})
    if not intervals:
        return chunks, intervals
    retained = []
    for chunk in chunks:
        keep = np.ones(len(chunk), dtype=bool)
        for interval in intervals:
            keep &= ~((chunk.index >= interval["start"]) & (chunk.index < interval["end"]))
        retained.append(chunk.iloc[np.flatnonzero(keep)])
    return retained, intervals


def device_clock_to_utc(values, *, basis, offset_minutes=None, evidence=None):
    """Interpret an explicitly selected device clock without DST inference."""
    index = pd.DatetimeIndex(values)
    if index.tz is not None:
        return utc_index(index)
    if basis == "unresolved" or not evidence:
        raise UncertainTimeError(
            "McRoberts absolute clock basis is unresolved. Packed OMX calendar "
            "fields do not establish UTC or local time; supply recording-specific "
            "clock_basis and clock_evidence before processing."
        )
    if basis == "utc":
        return index.tz_localize("UTC")
    if basis == "fixed_offset":
        if offset_minutes is None:
            raise UncertainTimeError("fixed_offset needs utc_offset_minutes.")
        return (index - pd.Timedelta(minutes=offset_minutes)).tz_localize("UTC")
    if basis == "europe_rome_wall":
        return pd.DatetimeIndex(parse_times(pd.Series(index), naive_zone=LOCAL_ZONE,
                                             role="verified OMX wall clock"))
    raise UncertainTimeError(f"Unknown device clock basis: {basis}")


def observation_gaps(values, *, frequency):
    """Half-open unobserved support; no wear, nonwear or wake labels implied."""
    index = utc_index(values)
    if index.has_duplicates or not index.is_monotonic_increasing:
        raise UncertainTimeError("Gap audit requires ingestion-resolved timestamps.")
    period = pd.Timedelta(seconds=1 / frequency)
    gaps = np.flatnonzero(np.diff(index.asi8) > 1.5e9 / frequency)
    return pd.DataFrame([
        {"start": index[i] + period, "end": index[i+1],
         "reason": "unobserved_acquisition_support"} for i in gaps
    ], columns=["start", "end", "reason"])


def mark_unknown_sleep(table, unknown):
    """Avoid reporting missing support as WASO or an awakening."""
    result = table.copy()
    result["unknown_time_seconds"] = 0.
    result["time_support_status"] = "observed"
    if unknown.empty or result.empty:
        return result
    for label, row in result.iterrows():
        if pd.isna(row.get("spt_start")) or pd.isna(row.get("spt_end")):
            continue
        seconds = sum(max(0., (min(row.spt_end, gap.end)-max(row.spt_start, gap.start)).total_seconds())
                      for gap in unknown.itertuples())
        result.loc[label, "unknown_time_seconds"] = seconds
        if seconds > 0:
            result.loc[label, "time_support_status"] = "incomplete_unknown_time"
            for name in ("WASO", "max_wake_gap"):
                if name in result:
                    result.loc[label, name] = pd.NaT
            for name in ("n_awakenings", "sleep_efficiency", "awakenings_per_hour_spt",
                         "fragmentation_awakenings_per_hour_tst"):
                if name in result:
                    result.loc[label, name] = np.nan
    return result
