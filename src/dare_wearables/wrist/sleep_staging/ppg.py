"""Native PPG continuity and diary-anchored 30-second epochs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .diary import local_timestamp

STAGES = ["Wake", "Light", "Deep", "REM"]
PROBABILITY_COLUMNS = ["p_wake", "p_light", "p_deep", "p_rem"]


@dataclass
class PPGSegment:
    first_epoch: int
    n_epochs: int
    waveform: pd.DataFrame


def load_ppg_window(path: str | Path, start, end, *, timezone="Europe/Rome", column="ppg") -> pd.DataFrame:
    """Filter the physical parquet timestamp column before decoding a whole week.

    Naive source times are interpreted in the explicitly configured source zone.
    UTC filtering retains real elapsed durations across daylight-saving changes.
    """
    import json
    schema = pq.read_schema(path)
    metadata = json.loads(schema.metadata[b"pandas"])
    index_fields = metadata.get("index_columns", [])
    if len(index_fields) != 1 or not isinstance(index_fields[0], str):
        raise ValueError("PPG parquet needs one physical DatetimeIndex column.")
    index_name = index_fields[0]
    import pyarrow as pa
    field = schema.field(index_name)
    if not pa.types.is_timestamp(field.type):
        raise ValueError("PPG index must contain timestamps.")
    if column not in schema.names:
        raise ValueError(f"PPG column {column!r} is missing.")
    lower = local_timestamp(start, timezone).tz_convert(field.type.tz or timezone)
    upper = local_timestamp(end, timezone).tz_convert(field.type.tz or timezone)
    if field.type.tz is None:
        lower, upper = lower.tz_localize(None), upper.tz_localize(None)
    frame = pd.read_parquet(path, engine="pyarrow", columns=[column],
                            filters=[(index_name, ">=", lower), (index_name, "<", upper)])
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("PPG requires a DatetimeIndex.")
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
    start_utc, end_utc = pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")
    return frame.loc[(frame.index >= start_utc) & (frame.index < end_utc)].rename(columns={column: "PPG"})


def prepare_ppg(frame: pd.DataFrame, start, end, *, sampling_hz=64.0,
                min_segment_minutes=5.0) -> tuple[pd.DataFrame, list[PPGSegment], dict]:
    """Split every missing/off-cadence sample and every nonfinite observation.

    Only complete 30-second epochs within a single continuous finite segment
    receive predictions. No filtering, polarity reversal or gap imputation.
    The upstream worker applies resampling and one global z-score per segment.
    """
    start, end = pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")
    seconds = (end - start).total_seconds()
    if seconds <= 0 or not np.isfinite(sampling_hz) or sampling_hz <= 0:
        raise ValueError("Positive window duration and sampling rate required.")
    idx = frame.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or idx.hasnans or idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("PPG timestamps must be timezone-aware, unique and increasing.")
    frame = frame.loc[(idx >= start) & (idx < end)].copy()
    frame.index = frame.index.as_unit("ns")
    starts = pd.date_range(start, periods=math.ceil(seconds / 30), freq="30s")
    epochs = pd.DataFrame({"epoch_start": starts, "epoch_end": [min(t + pd.Timedelta(seconds=30), end) for t in starts]})
    epochs["epoch_seconds"] = (epochs.epoch_end - epochs.epoch_start).dt.total_seconds()
    epochs["status"] = np.where(epochs.epoch_seconds == 30, "no_usable_ppg", "partial_diary_epoch")
    epochs["segment_id"] = pd.Series(pd.NA, index=epochs.index, dtype="Int64")
    for name in PROBABILITY_COLUMNS:
        epochs[name] = np.nan
    epochs["predicted_stage"] = pd.Series(pd.NA, index=epochs.index, dtype="string")
    values = frame["PPG"].to_numpy(dtype=float)
    times = frame.index.asi8
    delta = np.diff(times) / 1e9
    cadence = 1 / sampling_hz
    if len(delta) and not np.isclose(np.median(delta), cadence, rtol=0.02, atol=1e-6):
        raise ValueError("Median PPG cadence differs from configured sampling_hz.")
    finite = np.isfinite(values)
    cuts = np.flatnonzero(~np.isclose(delta, cadence, rtol=0.02, atol=1e-6) | ~finite[:-1] | ~finite[1:]) + 1
    edges = np.r_[0, cuts, len(frame)]
    segments = []
    rejected_short = rejected_constant = 0
    min_epochs = max(1, math.ceil(min_segment_minutes * 2))
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a or not finite[a:b].all():
            continue
        # A sample represents [timestamp, timestamp + native sampling period).
        tolerance = cadence * 0.02 + 1e-6
        first = max(0, math.ceil(((times[a] - start.value) / 1e9 - tolerance) / 30))
        stop = min(math.floor(seconds / 30), math.floor(((times[b-1] - start.value) / 1e9 + cadence + tolerance) / 30))
        if stop - first < min_epochs:
            rejected_short += 1
            continue
        if np.ptp(values[a:b]) == 0:
            rejected_constant += 1
            continue
        origin = start + pd.Timedelta(seconds=30 * first)
        waveform = frame.iloc[a:b].copy()
        waveform.index = pd.Index((waveform.index.asi8 - origin.value) / 1e9, name="elapsed_seconds")
        # Crop on the same grid; retain one boundary sample when available.
        waveform = waveform.loc[(waveform.index >= 0) & (waveform.index <= (stop-first)*30)]
        number = len(segments)
        epochs.loc[first:stop-1, ["status", "segment_id"]] = ["pending", number]
        segments.append(PPGSegment(first, stop-first, waveform))
    qc = dict(n_samples=len(frame), nonfinite_samples=int((~finite).sum()),
              cadence_breaks=int((~np.isclose(delta, cadence, rtol=0.02, atol=1e-6)).sum()),
              usable_segments=len(segments), short_segments=rejected_short, constant_segments=rejected_constant,
              finite_sample_hours=float(finite.sum() / sampling_hz / 3600),
              diary_hours=seconds / 3600, extended_length=seconds > 36000)
    return epochs, segments, qc


def validate_probabilities(values, n_epochs):
    probabilities = np.asarray(values, dtype=float)
    if (probabilities.shape != (n_epochs, 4) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid wav2sleep probabilities or epoch count.")
    return probabilities
