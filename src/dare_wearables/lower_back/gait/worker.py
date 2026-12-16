"""Pinned MobGap worker. Invoke through production.py from the study environment."""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from dare_wearables.common.output_state import _digest
from dare_wearables.common.time import TIME_POLICY, local_day_bounds, utc_index
from .options import GAIT_POLICY, UPSTREAM_COMMIT, UPSTREAM_TREE_SHA256

SENSOR = ['acc_x', 'acc_y', 'acc_z', 'gyr_x', 'gyr_y', 'gyr_z']
EMPTY_COLUMNS = {
    'bouts': ['wb_id', 'start', 'end', 'duration_s', 'n_strides', 'stride_duration_s',
              'cadence_spm', 'stride_length_m', 'walking_speed_mps', 'n_raw_initial_contacts',
              'n_turns', 'study_step_count', 'study_n_turns'],
    'sequences': ['gs_id', 'start', 'end', 'family', 'orientation_resolved', 'unresolved_reason'],
    'bout_qc': ['wb_id', 'start', 'end', 'orientation_resolved', 'unknown_sequences'],
    'strides': ['wb_id', 's_id', 'start', 'end', 'original_gs_id'],
    'contacts': ['gs_id', 'step_id', 'ic', 'lr_label'],
}
SCIENTIFIC_VERSIONS = {'mobgap': '1.2.0', 'numpy': '1.26.4', 'pandas': '3.0.6',
    'scipy': '1.17.0', 'scikit-learn': '1.6.1', 'numba': '0.68.0',
    'tpcp': '3.9.0', 'PyWavelets': '1.9.0', 'pyarrow': '23.0.0'}


def runtime():
    versions = {name: metadata.version(name) for name in SCIENTIFIC_VERSIONS}
    if versions != SCIENTIFIC_VERSIONS:
        raise ValueError('Gait worker scientific dependencies differ from the tested environment.')
    package = Path(metadata.distribution('mobgap').locate_file('mobgap'))
    assets = {str(p.relative_to(package)): _digest(p) for p in sorted(package.rglob('*'))
              if p.is_file() and '__pycache__' not in p.parts}
    tree = hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest()
    if tree != UPSTREAM_TREE_SHA256:
        raise ValueError('MobGap source/model assets differ from the reviewed upstream commit.')
    return dict(gait_policy=GAIT_POLICY, upstream_commit=UPSTREAM_COMMIT, mobgap_tree_sha256=tree,
        scientific_dependencies=versions, python=list(sys.version_info[:3]),
        packages={d.metadata['Name']: d.version for d in metadata.distributions()})


def validate_input(frame, info):
    index = utc_index(frame.index, role='production gait')
    if str(index.tz) != 'UTC' or index.has_duplicates or not index.is_monotonic_increasing or not len(index):
        raise ValueError('Gait requires unique increasing aware UTC input.')
    if str(frame.index.tz) != 'UTC':
        raise ValueError('Gait input must already use UTC.')
    cap = info.get('protocol_hours', 168.)
    if not isinstance(cap, (int, float)) or not 0 < cap <= 168 or index[-1]-index[0] > pd.Timedelta(hours=cap):
        raise ValueError('Prepared recording must respect its declared cap of at most 168 elapsed hours.')
    if (info.get('time_policy') != TIME_POLICY or info.get('orientation_basis') != 'calibrated_sensor'
            or info.get('acceleration_unit') != 'm/s2' or info.get('gyroscope_unit') != 'deg/s'):
        raise ValueError('Prepared input must declare the UTC policy, calibrated sensor axes and native units.')
    if 'wear' not in frame or frame.wear.isna().any() or not frame.wear.isin([True, False]).all():
        raise ValueError('Gait requires a complete boolean wear mask.')
    if not np.isfinite(frame[SENSOR].to_numpy()).all():
        raise ValueError('Nonfinite sensor input is unresolved; do not infer zero movement.')
    delta = np.diff(index.as_unit('ns').asi8) / 1e9
    observed = delta[delta < .015]
    if not np.allclose(observed, .01, rtol=.02, atol=.00005):
        raise ValueError('Native gait input must be 100 Hz; preserve gaps as discontinuities.')
    if info.get('cohort') not in ('HA', 'COPD', 'CHF', 'PD', 'MS', 'PFF'):
        raise ValueError('Unsupported gait cohort.')
    for name in ('sensor_height_m', 'participant_height_m'):
        if not isinstance(info.get(name), (float, int)) or not np.isfinite(info[name]) or info[name] <= 0:
            raise ValueError(f'Provide a finite positive {name}.')


def continuous_wear(day):
    wear = day.wear.to_numpy(dtype=bool)
    continuous = np.r_[False, np.isclose(np.diff(day.index.as_unit('ns').asi8)/1e9, .01, rtol=.02, atol=.00005)]
    if 'time_segment' in day:
        continuous[1:] &= day.time_segment.to_numpy()[1:] == day.time_segment.to_numpy()[:-1]
    same = wear & np.r_[False, wear[:-1]] & continuous
    starts = np.flatnonzero(wear & ~same)
    stops = np.flatnonzero(wear & ~np.r_[same[1:], False]) + 1
    return [(int(a), int(b)) for a, b in zip(starts, stops) if b-a >= 100]


def extract(frame, info, output):
    from .upstream import run_segment
    validate_input(frame, info)
    collected = {k: [] for k in ['bouts', 'sequences', 'bout_qc', 'strides', 'contacts']}
    days = []
    dates = pd.date_range(frame.index[0].tz_convert('Europe/Rome').date(),
                          frame.index[-1].tz_convert('Europe/Rome').date(), freq='D')
    for day_number, date in enumerate(dates, 1):
        first, stop = frame.index.searchsorted(local_day_bounds(date))
        day = frame.iloc[first:stop]
        if day.empty:
            continue
        segments = continuous_wear(day)
        processed = sum(b-a for a, b in segments)
        days.append(dict(day=day_number, date=str(date.date()), hours=len(day)/100/3600,
            nonwear_time_minutes=int((~day.wear).sum())/100/60,
            unprocessed_wear_seconds=(int(day.wear.sum())-processed)/100,
            processing_status='completed' if segments else 'insufficient_continuous_wear'))
        for segment_id, (a, b) in enumerate(segments):
            print(f'Gait day {day_number}, segment {segment_id}', flush=True)
            segment = day.iloc[a:b]
            result = run_segment(segment, info)
            result['contacts'] = result['pipeline'].raw_ic_list_
            for kind in collected:
                table = result[kind].reset_index().copy()
                if 'rule_obj' in table:
                    table['rule_obj'] = table.rule_obj.map(repr)
                if not table.empty:
                    if kind == 'contacts':
                        table['datetime'] = segment.index[table.ic.to_numpy(dtype=int)]
                    else:
                        start, end = table.start.to_numpy(dtype=int), table.end.to_numpy(dtype=int)
                        if not ((start >= 0) & (end > start) & (end <= len(segment))).all():
                            raise ValueError('Extracted interval exceeds native continuous support.')
                        table['start_time'] = segment.index[start]
                        table['end_time'] = segment.index[end-1] + pd.Timedelta(milliseconds=10)
                        if kind != 'strides':
                            table[['start', 'end']] += a
                table['day'], table['segment'] = day_number, segment_id
                collected[kind].append(table)
            del result
            gc.collect()
    for kind, tables in collected.items():
        table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=EMPTY_COLUMNS[kind]+['day', 'segment'])
        for column in (['datetime'] if kind == 'contacts' else ['start_time', 'end_time']):
            if column not in table:
                table[column] = pd.Series(index=table.index, dtype='datetime64[ns, UTC]')
        table.to_parquet(output / (kind + '.parquet'), index=False)
    pd.DataFrame(days).to_csv(output / 'days.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--request', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    installed = runtime()
    if args.probe:
        print(json.dumps(installed, sort_keys=True))
        return
    if args.request is None or args.output is None:
        parser.error('Provide --request and --output.')
    request = json.loads(args.request.read_text())
    if request['runtime'] != installed or _digest(request['input']) != request['input_sha256']:
        raise ValueError('Worker environment or prepared input changed.')
    args.output.mkdir(parents=True, exist_ok=False)
    extract(pd.read_parquet(request['input']), request['metadata'], args.output)
    if runtime() != installed or _digest(request['input']) != request['input_sha256']:
        raise ValueError('Worker environment or prepared input changed during extraction.')
    (args.output / 'complete.json').write_text(json.dumps(dict(runtime=installed,
        input_sha256=request['input_sha256'], outputs={p.name: _digest(p) for p in args.output.iterdir() if p.is_file()}), indent=2)+'\n')


if __name__ == '__main__':
    main()
