"""Publish a clock-only GP extraction refresh using saved selected minute tables."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .gp_dataset import _Sources, _manifest_path, _require, _code_identity
from ..common.output_state import _digest
from ..common.time import LOCAL_ZONE
from ..wrist.circadian.metrics import CIRCADIAN_CLOCK_POLICY, compute_l5_m5

FIELDS = ('L5TIME_num', 'M5TIME_num', 'L5TIME_clock', 'M5TIME_clock')
TABLES = ('aggregation/T0/sleep_T0_mean.csv', 'aggregation/T0/sleep_T0_median.csv',
          'aggregation/T0/overall_T0_sleep_mean.csv', 'aggregation/T0/overall_T0_sleep_median.csv',
          'dataset/fallspredict_bologna_T0.csv', 'dataset/fallspredict_bologna_T0_sleep_median.csv')


def _read_cells(path):
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        _require(fields and len(fields) == len(set(fields)), 'Missing/duplicate CSV headers.')
        return fields, list(reader)


def _write_cells(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def refresh_circadian_clock(parent_root, inventory_csv, output_root, *, execute=False):
    """Verify/plan by default; change only four clock fields in a new snapshot.

    Inventory columns: subject, visit, minute_file, metrics_file. Paths are
    absolute or relative to the inventory. Metrics must match a hashed source
    of the parent extraction. Saved minute inputs must reproduce all six legacy
    L5/M5 fields before conversion; no offset is inferred from a summary.
    """
    parent, inventory, target = (Path(p).expanduser().resolve()
                                 for p in (parent_root, inventory_csv, output_root))
    if target.exists():
        raise FileExistsError('Choose a new versioned output root.')
    _require(not (target.is_relative_to(parent) or parent.is_relative_to(target)),
             'Parent and output roots must not overlap.')
    _require(not inventory.is_relative_to(target), 'Inventory must be outside the output root.')
    sources = _Sources()
    proof = sources.json(parent / 'combined_gp_manifest.json')
    _require(proof.get('status') == 'completed' and proof.get('outputs_sha256'), 'Incomplete parent extraction.')
    _require('circadian_clock_policy' not in proof, 'Parent already has a clock refresh; select its original parent.')
    for relative, expected in proof['outputs_sha256'].items():
        sources.remember(_manifest_path(parent, relative), expected)
    actual = {p.resolve() for p in parent.rglob('*') if p.is_file() and p.name != '.DS_Store'}
    verified = {Path(p) for p in sources.hashes}
    _require(actual == verified, 'Parent contains unverified or missing files.')
    sources.remember(inventory)
    supplied = pd.read_csv(inventory, dtype='string', keep_default_na=False)
    _require(set(supplied) == {'subject', 'visit', 'minute_file', 'metrics_file'}, 'Invalid clock inventory columns.')
    _require(not supplied.duplicated(['subject', 'visit']).any(), 'Duplicate clock inventory keys.')
    _require(supplied.subject.str.fullmatch(r'\d+').all() and supplied.visit.eq('T0').all(), 'Invalid GP T0 keys.')
    tables = {}
    population = None
    for relative in TABLES:
        _require(relative in proof['outputs_sha256'], f'Missing verified extraction table: {relative}')
        fields, rows = _read_cells(parent / relative)
        _require({'subject', 'visit', *['circadian_' + f for f in FIELDS]}.issubset(fields), 'Missing clock fields.')
        keys = [(r['subject'], r['visit']) for r in rows]
        _require(len(keys) == len(set(keys)) and all(r.get('group', 'BO') == 'BO' for r in rows), 'Invalid extraction keys.')
        populated = {(r['subject'], r['visit']) for r in rows if _finite(r['circadian_L5TIME_num'])}
        if population is None:
            population = populated
        _require(populated == population, 'Clock populations disagree across extraction tables.')
        tables[relative] = (fields, rows)
    _require(set(map(tuple, supplied[['subject', 'visit']].to_numpy())) == population,
             'Inventory must cover exactly the populated circadian participants.')
    updates, metrics, legacy_fields, audit = {}, {}, {}, []
    for row in supplied.itertuples(index=False):
        def locate(value):
            p = Path(value).expanduser()
            return (inventory.parent / p).resolve() if not p.is_absolute() else p.resolve()
        minute_path, metrics_path = locate(row.minute_file), locate(row.metrics_file)
        _require(not any(p.is_relative_to(target)
                         for p in (minute_path, metrics_path)), 'Output overlaps a saved input.')
        expected = proof.get('source_files_sha256', {}).get(str(metrics_path))
        _require(expected is not None, 'Metrics are not a verified source of the parent extraction.')
        sources.remember(metrics_path, expected)
        sources.remember(minute_path)
        saved = pd.read_csv(metrics_path, float_precision='round_trip')
        _require(len(saved) == 1, 'Expected one saved circadian metrics row.')
        minute = pd.read_csv(minute_path, float_precision='round_trip')
        required = {'time', 'analysis_date', 'enmo_mg_imputed'}
        _require(required.issubset(minute), 'Missing selected minute evidence.')
        parsed = [pd.Timestamp(t) for t in minute.time]
        _require(parsed and all(t.tz is not None for t in parsed), 'Minute timestamps must be timezone aware.')
        minute.index = pd.DatetimeIndex(pd.to_datetime(parsed, utc=True), name='time')
        _require(minute.index.is_monotonic_increasing and not minute.index.has_duplicates,
                 'Unordered or duplicated minute instants; do not sort away clock evidence.')
        _require(np.isfinite(minute.enmo_mg_imputed).all(), 'Invalid saved imputed minute values.')
        legacy = compute_l5_m5(minute, clock_timezone='UTC')
        corrected = compute_l5_m5(minute)
        for field in ('L5VALUE', 'M5VALUE', *FIELDS[:2]):
            _require(np.isclose(legacy[field], saved[field].iloc[0], atol=1e-8, rtol=1e-10),
                     f'Saved minute evidence does not reproduce {field} for {row.subject}.')
        # Formatted legacy seconds can differ by one second due to historical
        # CSV parsing precision; numeric-hour reproduction is authoritative.
        for field in ('L5VALUE', 'M5VALUE'):
            _require(corrected[field] == legacy[field], 'Clock refresh changed an activity value.')
        key = (row.subject, row.visit)
        updates[key] = corrected
        fields, cells = _read_cells(metrics_path)
        legacy_fields[key] = {field: cells[0][field] for field in FIELDS}
        for field in FIELDS:
            cells[0][field] = str(corrected[field])
        metrics[key] = fields, cells
        local = minute.index.tz_convert(LOCAL_ZONE)
        for field in FIELDS:
            audit.append({'subject': row.subject, 'visit': row.visit, 'field': field,
                          'old': str(saved[field].iloc[0]), 'new': str(corrected[field]),
                          'minute_file': str(minute_path), 'metrics_file': str(metrics_path),
                          'start_utc': minute.index[0].isoformat(), 'end_utc': minute.index[-1].isoformat(),
                          'offset_hours_present': ','.join(map(str, sorted({t.utcoffset().total_seconds()/3600 for t in local}))),
                          'clock_policy': CIRCADIAN_CLOCK_POLICY})
    report = {'status': 'planned', 'policy': CIRCADIAN_CLOCK_POLICY, 'parent_root': str(parent),
              'output_root': str(target), 'participants': len(updates), 'tables': list(TABLES),
              'changed_fields': ['circadian_' + f for f in FIELDS],
              'signal_processing_executed': False, 'model_inference_executed': False,
              'minute_provenance': 'Hashed at refresh; bound to parent metrics by reproducing saved L5/M5 values and UTC numeric start times.'}
    for fields, rows in tables.values():
        for row in rows:
            key = (row['subject'], row['visit'])
            if key in updates:
                for field in FIELDS:
                    cell, evidence = row['circadian_' + field], legacy_fields[key][field]
                    _require(np.isclose(float(cell), float(evidence), atol=1e-8, rtol=1e-10)
                             if field.endswith('_num') else cell == evidence,
                             'Extraction clock disagrees with verified participant metrics.')
    sources.verify()
    if not execute:
        return report
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.circadian-clock-', dir=target.parent) as temp:
        stage = Path(temp) / 'results'
        shutil.copytree(parent, stage, ignore=shutil.ignore_patterns('.DS_Store'))
        (stage / 'audits').mkdir(exist_ok=True)
        parents = stage / 'parents'
        parents.mkdir()
        for relative in ('combined_gp_manifest.json', 'validation.json', 'audits/source_files.csv'):
            p = stage / relative
            if p.exists():
                shutil.move(p, parents / p.name)
        for relative, (fields, rows) in tables.items():
            for row in rows:
                key = (row['subject'], row['visit'])
                if key not in updates:
                    continue
                for field in FIELDS:
                    row['circadian_' + field] = str(updates[key][field])
            _write_cells(stage / relative, fields, rows)
            original_fields, original_rows = _read_cells(parent / relative)
            reread_fields, reread_rows = _read_cells(stage / relative)
            _require(original_fields == reread_fields and len(original_rows) == len(reread_rows), 'Extraction structure changed.')
            unaffected = set(fields) - set(report['changed_fields'])
            _require(all(all(a[f] == b[f] for f in unaffected) for a, b in zip(original_rows, reread_rows)),
                     'Clock refresh changed a nonclock cell.')
        for (subject, visit), (fields, cells) in metrics.items():
            folder = stage / 'circadian' / subject / visit
            folder.mkdir(parents=True)
            _write_cells(folder / 'circadian_metrics.csv', fields, cells)
        pd.DataFrame(audit).to_csv(stage / 'audits/circadian_clock_changes.csv', index=False)
        pd.DataFrame([{'source_file': p, 'sha256': h, 'size_bytes': sources.stats[p][0], 'mtime_ns': sources.stats[p][1]}
                      for p, h in sorted(sources.hashes.items())]).to_csv(stage / 'audits/source_files.csv', index=False)
        sources.verify()
        validation = {'status': 'passed', 'participants_refreshed': len(updates),
                      'variants': proof.get('validation', {}).get('variants', {}),
                      'all_other_cells_unchanged': True, 'source_files_unchanged': True,
                      'legacy_numeric_metrics_reproduced': True,
                      'signal_processing_executed': False, 'model_inference_executed': False}
        (stage / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
        manifest = {**proof, 'status': 'completed', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                    'output': str(target), 'circadian_clock_policy': CIRCADIAN_CLOCK_POLICY,
                    'clock_refresh': report | {'status': 'completed'}, 'validation': validation,
                    'source_files_verified': len(sources.hashes),
                    'saved_table_aggregation_executed': False, 'saved_table_clock_refresh_executed': True,
                    'source_files_sha256': sources.hashes, 'source_code_sha256': _code_identity(),
                    'parent_manifest_sha256': sources.hashes[str(parent / 'combined_gp_manifest.json')],
                    'outputs_sha256': {str(p.relative_to(stage)): _digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}}
        # Do not relabel the parent's execution commit as this refresh's commit.
        if 'source_commit' in manifest:
            manifest['parent_source_commit'] = manifest.pop('source_commit')
        if 'source_tree' in manifest:
            manifest['parent_source_tree'] = manifest.pop('source_tree')
        if 'builder_sha256' in manifest:
            manifest['parent_builder_sha256'] = manifest.pop('builder_sha256')
        (stage / 'combined_gp_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if target.exists():
            raise FileExistsError('Output appeared during refresh; existing data preserved.')
        stage.rename(target)
    return report | {'status': 'completed', 'validation': validation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-root', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--run', action='store_true', help='Publish; otherwise verify/plan only.')
    args = parser.parse_args()
    print(json.dumps(refresh_circadian_clock(args.parent_root, args.inventory, args.output_root, execute=args.run), indent=2))


if __name__ == '__main__':
    main()
