"""One acquisition-time protocol window for all Empatica analysis streams."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dare_wearables.common.output_state import _digest
from dare_wearables.common.time import LOCAL_ZONE, TIME_POLICY, UncertainTimeError, instant, utc_index, parse_times

WINDOW_POLICY = 'empatica-tracker-first-acc-168h-v1'


@dataclass(frozen=True)
class RecordingWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    tracker_midnight: pd.Timestamp
    tracker_sha256: str

    def to_dict(self):
        return dict(policy=WINDOW_POLICY, time_policy=TIME_POLICY,
            start=self.start.isoformat(), end=self.end.isoformat(),
            tracker_midnight=self.tracker_midnight.isoformat(), tracker_sha256=self.tracker_sha256,
            anchor='first retained accelerometer acquisition sample', elapsed_hours=168,
            interval='start inclusive, end exclusive')


def _identity(path):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=8)
def _tracker(identity):
    path = identity[0]
    table = pd.read_excel(path, sheet_name='Recruitment', skiprows=1)
    return table, _digest(path)


def tracker_midnight(table, subject, visit):
    column = f'Data {visit} reale'
    if 'codice pseudo partecipante' not in table or column not in table:
        raise UncertainTimeError(f'Recruitment tracker lacks participant or {column} column.')
    ids = pd.to_numeric(table['codice pseudo partecipante'], errors='coerce')
    selected = table.loc[ids.eq(int(subject)), column]
    if len(selected) != 1 or pd.isna(selected.iloc[0]):
        raise UncertainTimeError(f'{subject}/{visit}: expected exactly one known tracker recording date.')
    date = pd.to_datetime(selected.iloc[0], dayfirst=True, errors='raise')
    if date.tz is not None:
        date = date.tz_convert(LOCAL_ZONE).tz_localize(None)
    return instant(date.normalize(), naive_zone=LOCAL_ZONE, role='tracker recording day')


def _first_retained_sample(path, lower):
    """Read bounded timestamp batches, skipping row groups entirely before cutoff."""
    source = pq.ParquetFile(path)
    schema = source.schema_arrow
    columns = json.loads(schema.metadata[b'pandas'])['index_columns']
    if len(columns) != 1 or not isinstance(columns[0], str):
        raise UncertainTimeError('Protocol anchor requires one physical acquisition timestamp index.')
    column = columns[0]
    dtype = schema.field(column).type
    if not pa.types.is_timestamp(dtype) or dtype.tz != 'UTC':
        raise UncertainTimeError('Protocol anchor requires reconstructed aware UTC acceleration.')
    position = schema.get_field_index(column)
    for group in range(source.num_row_groups):
        stats = source.metadata.row_group(group).column(position).statistics
        if stats is not None and stats.has_min_max and pd.Timestamp(stats.max) < lower:
            continue
        for batch in source.iter_batches(batch_size=65536, row_groups=[group], columns=[column]):
            values = utc_index(batch.column(0).to_pandas(), role='protocol acquisition anchor')
            if values.has_duplicates or not values.is_monotonic_increasing:
                raise UncertainTimeError('Protocol anchor contains duplicate or backward acquisition timestamps.')
            eligible = values[values >= lower]
            if len(eligible):
                return eligible[0]
    raise UncertainTimeError('No accelerometer acquisition sample exists on or after the tracker recording day.')


@lru_cache(maxsize=512)
def _resolve(acc_identity, tracker_identity, subject, visit):
    table, digest = _tracker(tracker_identity)
    lower = tracker_midnight(table, subject, visit)
    start = _first_retained_sample(acc_identity[0], lower)
    return RecordingWindow(start, start + pd.Timedelta(hours=168), lower, digest)


def recording_window(acc_path, recruitment_tracker_path=None, *, subject=None, visit=None):
    """Omitting the tracker retains explicit historical/unbounded behavior."""
    if recruitment_tracker_path is None:
        return None
    acc_path = Path(acc_path)
    subject = subject if subject is not None else acc_path.parents[2].name
    visit = visit if visit is not None else acc_path.parents[1].name
    return _resolve(_identity(acc_path), _identity(recruitment_tracker_path), str(subject), str(visit))


def clip_signal(frame, window):
    if window is None:
        return frame
    index = utc_index(frame.index)
    result = frame.loc[(index >= window.start) & (index < window.end)].copy()
    result.attrs['recording_window'] = window.to_dict()
    return result


def clip_intervals(table, window, start='spt_start', end='spt_end'):
    """Clip interval support without extending gaps or changing sample instants."""
    if window is None or table.empty:
        return table
    result = table.copy()
    for column in (start, end):
        result[column] = parse_times(result[column], naive_zone=LOCAL_ZONE, role="protocol interval")
    result['protocol_window_clipped'] = (result[start] < window.start) | (result[end] > window.end)
    result[start] = result[start].clip(lower=window.start)
    result[end] = result[end].clip(upper=window.end)
    return result.loc[result[end] > result[start]].copy()


def save_window(folder, window):
    if window is None:
        (Path(folder) / 'recording_window.json').unlink(missing_ok=True)
    else:
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / 'recording_window.json').write_text(json.dumps(window.to_dict(), indent=2)+'\n')
