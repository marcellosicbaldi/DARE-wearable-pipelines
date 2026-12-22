"""Publish nightly diary/HDCZA fallback from verified saved VH2015 tables."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .circadian_refresh import _read_cells, _write_cells
from .gp_dataset import _Sources, _manifest_path, _require, _code_identity
from .nightly_sleep import select_sleep_nights, aggregate_selected_sleep, NIGHTLY_SLEEP_POLICY
from .sleep_selection import order_primary_sleep_columns
from ..common.output_state import _digest


def sleepnet_window_audit(selected, run, sources):
    """Audit exact inference context, not just overlapping scored epoch coverage.

    A different SPT needs new inference because the recurrent context changes.
    Complete-window reuse is conditional on the same recorded inputs/model.
    Unscored gaps in an already completed context are not new inference work.
    """
    run = Path(run).resolve()
    plan = sources.json(run / 'manifest.json')
    cache = {}
    for subject in selected.subject.unique():
        folder = run / 'subjects' / str(subject)
        complete = folder / 'complete.json'
        windows = pd.DataFrame(columns=['spt_start', 'spt_end'])
        if complete.is_file():
            hashes = sources.json(complete)
            for name in ('inference_windows.csv', 'sleepnet_epochs.csv', 'runtime.json'):
                _require(name in hashes, f'Incomplete SleepNet completion evidence: {subject}')
                sources.remember(_manifest_path(folder, name), hashes[name])
            windows = pd.read_csv(folder / 'inference_windows.csv')
            for column in ('spt_start', 'spt_end'):
                windows[column] = pd.to_datetime(windows[column], utc=True)
        cache[subject] = windows
    counts = selected.groupby(['subject', 'visit']).size()
    rows = []
    for row in selected.itertuples(index=False):
        windows = cache[row.subject]
        exact = windows.spt_start.eq(row.spt_start) & windows.spt_end.eq(row.spt_end)
        rows.append(dict(subject=row.subject, visit=row.visit, night_date=row.night_date,
            selected_source=row.selected_source, spt_start=row.spt_start, spt_end=row.spt_end,
            existing_exact_context=bool(exact.any()), additional_inference_needed=not bool(exact.any()),
            primary_analysis_supported=bool(counts.loc[(row.subject, row.visit)] >= 3),
            inference_reason='existing_complete_exact_spt' if exact.any() else 'no_completed_exact_spt_context',
            reference_run=str(run), reuse_condition='same recorded signal/calibration/model identity; never reuse overlapping context by clipping'))
    return pd.DataFrame(rows)


def refresh_sleep_nights(parent_root, nightly_root, output_root, *, sleepnet_run=None, execute=False):
    parent, nightly, target = (Path(p).expanduser().resolve() for p in (parent_root, nightly_root, output_root))
    _require(not target.exists(), 'Choose a new versioned output root.')
    for root in (parent, nightly):
        _require(not target.is_relative_to(root) and not root.is_relative_to(target), 'Source and output roots must not overlap.')
    sources = _Sources()
    proof = sources.json(parent / 'combined_gp_manifest.json')
    _require(proof.get('status') == 'completed', 'Parent extraction is incomplete.')
    for rel, expected in proof['outputs_sha256'].items():
        sources.remember(_manifest_path(parent, rel), expected)
    night_proof = sources.json(nightly / 'sleep_policy_refresh.json')
    _require(night_proof.get('status') == 'completed' and night_proof['policy'] == proof['sleep_time_policy'], 'Incompatible saved nightly time policy.')
    _require(night_proof['options'] == proof['sleep_missing_time'], 'Missing-time options changed.')
    for rel, expected in night_proof['outputs_sha256'].items():
        sources.remember(_manifest_path(nightly, rel), expected)
    qc_rel = 'aggregation/T0/sleep_T0_wear_qc.csv'
    _require(qc_rel in night_proof['outputs_sha256'], 'Saved wear-qualified nightly audit is not verified.')
    candidates = pd.read_csv(nightly / qc_rel, dtype={'subject': 'string', 'visit': 'string'})
    for subject in candidates.subject.unique():
        rel = f'wrist/{subject}/T0/Empatica/sleep_circadian/sleep_output_all_guiders.csv'
        _require(rel in night_proof['outputs_sha256'], 'Missing verified VH2015 nightly table: ' + rel)
        table = pd.read_csv(nightly / rel)
        _require('sleep_wake_algorithm' not in table or not table.sleep_wake_algorithm.eq('sleepnet').any(), 'This refresh uses VH2015 nightly values only.')
    selected, audit = select_sleep_nights(candidates)
    _require(selected.sleep_time_support_policy.eq(proof['sleep_time_policy']).all(), 'Selected nightly time policy changed.')
    _require(selected.sleep_missing_max_seconds.eq(proof['sleep_missing_time']['max_seconds']).all(), 'Selected missing-time cap changed.')
    _require(selected.sleep_missing_assume_sleep.eq(proof['sleep_missing_time']['assume_missing_sleep']).all(), 'Selected missing-time assumption changed.')
    summaries = {}
    for method in ('mean', 'median'):
        subjects = pd.read_csv(parent / f'aggregation/T0/sleep_T0_{method}.csv', dtype={'subject': 'string', 'visit': 'string'})
        summaries[method] = aggregate_selected_sleep(selected, subjects, method=method)
    window_audit = sleepnet_window_audit(selected, sleepnet_run, sources) if sleepnet_run else None
    for _, recording in selected.groupby(['subject', 'visit']):
        ordered = recording.sort_values('spt_start')
        _require(not (ordered.spt_start.iloc[1:].to_numpy() < ordered.spt_end.iloc[:-1].to_numpy()).any(), 'Selected SPTs overlap.')
    report = dict(sleep_selection_policy=NIGHTLY_SLEEP_POLICY, selected_nights=len(selected),
        selected_subjects=int(selected.subject.nunique()), selection_status_counts=audit.selection_status.value_counts().to_dict(),
        mean_sleep_source_counts=summaries['mean'].sleep_source.fillna('unavailable').value_counts().to_dict(),
        signal_processing_executed=False, model_inference_executed=False)
    if window_audit is not None:
        required = window_audit.additional_inference_needed & window_audit.primary_analysis_supported
        report['sleepnet'] = dict(additional_windows_all=int(window_audit.additional_inference_needed.sum()),
            additional_windows_supported_primary=int(required.sum()), additional_subjects_supported_primary=int(window_audit.loc[required, 'subject'].nunique()),
            reference_run=str(Path(sleepnet_run).resolve()))
    if not execute:
        sources.verify()
        return {'status': 'planned', **report}
    target.parent.mkdir(parents=True, exist_ok=True)
    changes, variants = [], {}
    with TemporaryDirectory(prefix='.sleep-night-refresh-', dir=target.parent) as temp:
        stage = Path(temp) / 'results'
        shutil.copytree(parent, stage)
        (stage / 'audits').mkdir(exist_ok=True)
        record = stage / 'parents/v3'
        record.mkdir(parents=True)
        for name in ('combined_gp_manifest.json', 'validation.json'):
            shutil.copy2(parent / name, record / name)
        selected.to_csv(stage / 'audits/selected_sleep_nights.csv', index=False)
        audit.to_csv(stage / 'audits/sleep_night_selection.csv', index=False)
        if window_audit is not None:
            window_audit.to_csv(stage / 'audits/sleepnet_window_requirements.csv', index=False)
        primary_fields = [c for c in summaries['mean'] if c.startswith('sleep_')]
        all_fields = None
        for method, summary in summaries.items():
            lookup = summary.set_index(['subject', 'visit']).to_dict('index')
            paths = [f'aggregation/T0/sleep_T0_{method}.csv', f'aggregation/T0/overall_T0_sleep_{method}.csv',
                     'dataset/fallspredict_bologna_T0' + ('' if method == 'mean' else '_sleep_median') + '.csv']
            for rel in paths:
                fields, rows = _read_cells(parent / rel)
                updated_fields = list(dict.fromkeys(fields + primary_fields))
                updated_fields = list(order_primary_sleep_columns(pd.DataFrame(columns=updated_fields)).columns)
                for row in rows:
                    key = (row['subject'], row['visit'])
                    updated = lookup.get(key)
                    for column in primary_fields:
                        old = row.get(column, 'NaN')
                        value = updated.get(column) if updated is not None else pd.NA
                        new = 'NaN' if pd.isna(value) else str(value)
                        row[column] = new
                        if old != new:
                            changes.append(dict(subject=key[0], visit=key[1], variant=method, table=rel, variable=column, before=old, after=new))
                _write_cells(stage / rel, updated_fields, rows)
                saved_fields, saved = _read_cells(stage / rel)
                original_fields, original = _read_cells(parent / rel)
                unchanged = [c for c in original_fields if c not in primary_fields]
                _require([{c: r[c] for c in unchanged} for r in saved] == [{c: r[c] for c in unchanged} for r in original], 'Unrelated cells changed.')
                if rel.startswith('dataset/'):
                    final = pd.read_csv(stage / rel, dtype={'subject': 'string', 'visit': 'string'})
                    coverage = pd.DataFrame({'variable': final.columns, 'nonmissing_subjects': final.notna().sum().to_numpy(), 'total_subjects': len(final)})
                    coverage.to_csv(stage / f'audits/column_coverage_{method}.csv', index=False)
                    variants[method] = {'subjects': len(final), 'columns': len(final.columns),
                        'finite_tst': int(final.sleep_tst_min.notna().sum()), 'finite_waso': int(final.sleep_waso_min.notna().sum()),
                        'source_counts_all_selected_support': final.sleep_source.fillna('unavailable').value_counts().to_dict(),
                        'source_counts_three_tst_nights': final.loc[final.sleep_tst_min.notna(), 'sleep_source'].value_counts().to_dict()}
                    if all_fields is None:
                        all_fields = list(final)
                    _require(list(final) == all_fields, 'Alternative schemas differ.')
        pd.DataFrame(changes).to_csv(stage / 'audits/nightly_fallback_changes.csv', index=False)
        pd.concat([frame.assign(sleep_method=method) for method, frame in summaries.items()], ignore_index=True).to_csv(
            stage / 'audits/selected_sleep_assumptions.csv', index=False)
        validation = {'status': 'passed', 'variants': variants, 'unique_selected_local_nights': True,
            'no_selected_spt_overlaps': True, 'non_primary_cell_strings_unchanged': True,
            'three_nights_per_metric': True, 'source_files_unchanged': True, **report}
        (stage / 'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
        sources.verify()
        output_manifest = {**proof, 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'output': str(target),
            'sleep_selection': 'eligible diary SPT per Rome noon-to-noon night, otherwise eligible HDCZA; pooled nightly metric values',
            'sleep_selection_policy': NIGHTLY_SLEEP_POLICY, 'nightly_refresh': {'parent_root': str(parent), 'nightly_root': str(nightly), **report},
            'validation': validation, 'nightly_refresh_source_files_sha256': sources.hashes,
            'saved_nightly_aggregation_executed': True,
            'nightly_refresh_source_code_sha256': _code_identity(), 'signal_processing_executed': False, 'model_inference_executed': False,
            'outputs_sha256': {str(p.relative_to(stage)): _digest(p) for p in sorted(stage.rglob('*')) if p.is_file() and p != stage / 'combined_gp_manifest.json'}}
        (stage / 'combined_gp_manifest.json').write_text(json.dumps(output_manifest, indent=2)+'\n')
        _require(not target.exists(), 'Output appeared during publication.')
        stage.rename(target)
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent-root', 'nightly-root', 'output-root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--sleepnet-run', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(refresh_sleep_nights(args.parent_root, args.nightly_root, args.output_root,
          sleepnet_run=args.sleepnet_run, execute=args.run), indent=2))


if __name__ == '__main__':
    main()
