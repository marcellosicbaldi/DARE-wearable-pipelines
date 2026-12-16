"""Study-environment bridge to the independently pinned production gait worker."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from dare_wearables.common.output_state import _digest
from dare_wearables.common.time import TIME_POLICY
from .options import GAIT_POLICY, GaitOptions


def worker_environment():
    env = os.environ.copy()
    # A wheel may live beside the study environment's older dependencies.
    # Import only our package through its explicit package path, never add that
    # entire site-packages directory (or an inherited PYTHONPATH) to the worker.
    env.pop('PYTHONPATH', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[name] = '1'
    env['POLARS_MAX_THREADS'] = '4'
    return env


def worker_command(options, *arguments):
    package = str(Path(__file__).resolve().parents[2])
    bootstrap = (
        'import importlib.util,runpy,sys;'
        f'p={package!r};'
        's=importlib.util.spec_from_file_location("dare_wearables",p+"/__init__.py",submodule_search_locations=[p]);'
        'm=importlib.util.module_from_spec(s);sys.modules["dare_wearables"]=m;s.loader.exec_module(m);'
        'runpy.run_module("dare_wearables.lower_back.gait.worker",run_name="__main__")'
    )
    return [options.executable(), '-c', bootstrap, *arguments]


def probe(options):
    options.validate()
    if options.engine == 'legacy':
        return {'gait_policy': 'legacy-episode-v1'}
    call = subprocess.run(worker_command(options, '--probe'),
                          env=worker_environment(), capture_output=True, text=True)
    if call.returncode:
        raise RuntimeError('Pinned gait worker validation failed:\n' + call.stderr[-6000:])
    return json.loads(call.stdout)


def export_study_tables(engine, output, info):
    """Keep the existing study aggregation, thresholds and counting convention."""
    from .daily import WB_COLUMNS, aggregate_bouts
    raw = pd.read_parquet(engine / 'bouts.parquet')
    if raw.empty:
        bouts = pd.DataFrame(columns=WB_COLUMNS + ['step_count', 'day']).astype(float)
    else:
        bouts = raw[WB_COLUMNS].copy()
        bouts['n_raw_initial_contacts'] = raw.study_step_count
        bouts['n_turns'] = raw.study_n_turns
        bouts['step_count'] = raw.study_step_count
        bouts['day'] = raw.day
    days = pd.read_csv(engine / 'days.csv')
    summaries = []
    for day in days.itertuples():
        selected = bouts.loc[bouts.day.eq(day.day)].drop(columns=['day', 'step_count']).reset_index(drop=True)
        selected.index.name = 'wb_id'
        agg = aggregate_bouts(selected, cohort=info['cohort'], sensor_height_m=info['sensor_height_m'],
                              participant_height_m=info['participant_height_m'])
        agg['step_count'] = bouts.loc[bouts.day.eq(day.day), 'step_count'].sum()
        if day.processing_status != 'completed':
            agg.loc[:, :] = np.nan
        agg['ID'], agg['day'], agg['date'] = info['subject'], day.day, day.date
        for field in ['hours', 'nonwear_time_minutes', 'unprocessed_wear_seconds', 'processing_status']:
            agg[field] = getattr(day, field)
        agg['nonwear_time_percent'] = 100 * day.nonwear_time_minutes / (day.hours*60)
        summaries.append(agg)
    prefix = info['subject'] + '_'
    bouts.to_csv(output / (prefix + 'per_wb.csv'), index=False)
    pd.concat(summaries, ignore_index=True).to_csv(output / (prefix + 'day_aggregation.csv'), index=False)
    dated = raw.reindex(columns=['start_time', 'end_time', 'day']).rename(columns={'start_time': 'start', 'end_time': 'end'})
    dated.to_csv(output / (prefix + 'walking_bouts_datetime.csv'), index=False)
    pd.read_parquet(engine / 'sequences.parquet').to_csv(output / (prefix + 'orientation_qc.csv'), index=False)
    pd.read_parquet(engine / 'bout_qc.parquet').to_csv(output / (prefix + 'walking_bout_orientation_qc.csv'), index=False)
    days[['day', 'date', 'processing_status']].rename(columns={'processing_status': 'status'}).assign(reason='').to_csv(
        output / (prefix + 'gait_status.csv'), index=False)


def run_prepared(input_path, info, output, *, options=None, expected_runtime=None):
    """Run one prepared recording atomically, refusing any existing output path."""
    options = options or GaitOptions()
    if options.engine != 'mobgap_trust_gravity':
        raise ValueError('Prepared recording command requires the production upstream engine.')
    input_path, output = Path(input_path).absolute(), Path(output).absolute()
    if not input_path.is_file() or output.exists() or input_path.is_relative_to(output):
        raise ValueError('Provide a prepared input file and a new output directory.')
    installed = probe(options)
    if expected_runtime is not None and installed != expected_runtime:
        raise ValueError('Gait environment changed after the run was frozen.')
    input_hash = _digest(input_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gait-', dir=output.parent) as temporary:
        staging = Path(temporary)
        request = dict(input=str(input_path), input_sha256=input_hash, runtime=installed, metadata=info)
        request_file = staging / 'request.json'
        request_file.write_text(json.dumps(request, indent=2, default=str)+'\n')
        engine = staging / 'native'
        with (staging / 'worker.log').open('w') as log:
            call = subprocess.run(worker_command(options, '--request', str(request_file), '--output', str(engine)),
                env=worker_environment(), stdout=log, stderr=subprocess.STDOUT)
        if call.returncode:
            raise RuntimeError('Production gait worker failed:\n' + (staging / 'worker.log').read_text()[-6000:])
        completion = json.loads((engine / 'complete.json').read_text())
        if completion['runtime'] != installed or completion['input_sha256'] != input_hash:
            raise ValueError('Worker completion provenance mismatch.')
        for name, sha in completion['outputs'].items():
            if _digest(engine / name) != sha:
                raise ValueError('Worker output failed integrity verification.')
        export_study_tables(engine, staging, info)
        if _digest(input_path) != input_hash or probe(options) != installed:
            raise ValueError('Prepared input or gait environment changed during processing.')
        # Retain hashes and metadata, not a path to the temporary transport file.
        request_file.unlink()
        sources = {p.name: _digest(p) for p in Path(__file__).parent.glob('*.py')}
        manifest = dict(schema=1, gait_policy=GAIT_POLICY, time_policy=TIME_POLICY,
            created_at_utc=datetime.now(timezone.utc).isoformat(), runtime=installed,
            input_sha256=input_hash, metadata=info, sources=sources,
            orientation='MobGap trust_gravity only; calibrated sensor input; no episode correction',
            aggregation='Existing study MobGap 1.0 thresholds, event counts and support rules',
            outputs={str(p.relative_to(staging)): _digest(p) for p in staging.rglob('*') if p.is_file()})
        (staging / 'gait_manifest.json').write_text(json.dumps(manifest, indent=2, default=str)+'\n')
        staging.rename(output)
    return output


def run_calibrated(frame, *, subject, cohort, sensor_height_m, participant_height_m, save_folder,
                   options=None):
    if frame.attrs.get('orientation_basis') == 'episode_corrected':
        raise ValueError('Production gait must receive calibrated sensor axes before episode correction.')
    info = dict(subject=str(subject), cohort=cohort, sensor_height_m=sensor_height_m,
        participant_height_m=participant_height_m, time_policy=TIME_POLICY, orientation_basis='calibrated_sensor',
        acceleration_unit='m/s2', gyroscope_unit='deg/s',
        timestamp_provenance=frame.attrs.get('timestamp_quality', {}))
    output = Path(save_folder).absolute()
    if output.exists():
        raise ValueError('Use a new gait output directory; existing results are preserved.')
    output.parent.mkdir(parents=True, exist_ok=True)
    from .worker import SENSOR  # no MobGap import or worker runtime initialization
    columns = SENSOR + ['wear'] + (['time_segment'] if 'time_segment' in frame else [])
    with tempfile.TemporaryDirectory(prefix='.gait-input-', dir=output.parent) as temporary:
        input_path = Path(temporary) / 'calibrated.parquet'
        transport = frame[columns].copy(deep=False)
        transport.attrs = {}  # provenance is carried in the explicit request
        transport.to_parquet(input_path)
        return run_prepared(input_path, info, output, options=options)


def main():
    parser = argparse.ArgumentParser(description='Run production gait on verified calibrated UTC input, without refitting preprocessing.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-python', required=True)
    args = parser.parse_args()
    run_prepared(args.input, json.loads(args.metadata.read_text()), args.output,
                 options=GaitOptions(worker_python=args.worker_python))


if __name__ == '__main__':
    main()
