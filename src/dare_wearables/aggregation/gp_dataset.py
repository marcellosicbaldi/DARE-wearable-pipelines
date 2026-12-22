"""Assemble a GP-only T0 dataset from verified saved wrist and gait outputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
import tomllib

import numpy as np
import pandas as pd

from .analysis_exclusions import AnalysisExclusions, apply_analysis_exclusions
from .cohorts import KEYS, read_sensor_export
from .gait import write_gait_exports
from .gait_support import GaitQualityRule
from .redcap import process_redcap, merge_redcap_with_sensors
from .sleep_selection import order_primary_sleep_columns
from .nightly_sleep import select_sleep_nights, aggregate_selected_sleep, attach_selected_sleep, NIGHTLY_SLEEP_POLICY
from ..common.output_state import _digest
from ..common.time import TIME_POLICY
from ..wrist.sleep.time_support import SLEEP_TIME_SUPPORT_POLICY, SleepMissingTimeOptions

ASSEMBLY_POLICY = 'gp-dataset-assembly-v1'
GAIT_POLICY = 'mobgap-ionescu-trust-gravity-v1'
CLOCK_POLICY = 'italian-setup-fixed-v1'
DOMAIN_FILES = {'HR': 'beliefppg_hr_T0_median.csv', 'HRV': 'hrv_T0_median.csv',
                'activity': 'activity_intensity_T0.csv'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class GPAssemblyConfig:
    wrist_root: Path
    gait_run: Path
    redcap_csv: Path
    output_root: Path
    fratup_dir: Path | None = None
    gait_metadata_csv: Path | None = None
    sleep_methods: tuple[str, ...] = ('mean', 'median')
    min_gait_wear_hours: float = 16.
    gait_quality: GaitQualityRule = field(default_factory=GaitQualityRule)

    def __post_init__(self):
        for name in ('wrist_root', 'gait_run', 'redcap_csv', 'output_root', 'fratup_dir', 'gait_metadata_csv'):
            value = getattr(self, name)
            if value is not None:
                _require(bool(str(value).strip()), f'{name} must be a nonempty path.')
                object.__setattr__(self, name, Path(value).expanduser().resolve())
        methods = tuple(self.sleep_methods)
        _require(bool(methods) and len(set(methods)) == len(methods)
                 and set(methods).issubset({'mean', 'median'}), 'Choose unique mean/median sleep methods.')
        object.__setattr__(self, 'sleep_methods', methods)
        _require(not isinstance(self.min_gait_wear_hours, bool)
                 and np.isfinite(self.min_gait_wear_hours) and self.min_gait_wear_hours > 0,
                 'min_gait_wear_hours must be finite and positive.')
        if isinstance(self.gait_quality, dict):
            object.__setattr__(self, 'gait_quality', GaitQualityRule(**self.gait_quality))
        _require(isinstance(self.gait_quality, GaitQualityRule), 'gait_quality must define a GaitQualityRule.')

    @classmethod
    def from_toml(cls, path):
        path = Path(path).expanduser().resolve()
        with path.open('rb') as stream:
            data = tomllib.load(stream)
        _require(set(data) == {'gp_assembly'} and isinstance(data['gp_assembly'], dict),
                 'Expected one [gp_assembly] configuration section.')
        values = dict(data['gp_assembly'])
        _require(not set(values).difference(cls.__dataclass_fields__), 'Unknown GP assembly setting.')
        for name in ('wrist_root', 'gait_run', 'redcap_csv', 'output_root', 'fratup_dir', 'gait_metadata_csv'):
            if name in values:
                value = values[name]
                _require(isinstance(value, str) and bool(value.strip()), f'{name} must be a nonempty string.')
                expanded = Path(value).expanduser()
                values[name] = expanded if expanded.is_absolute() else path.parent / expanded
        return cls(**values)


def _record_stat(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


class _Sources:
    def __init__(self):
        self.hashes, self.stats = {}, {}

    def remember(self, path, expected=None):
        path = Path(path).resolve()
        before = _record_stat(path)
        value = _digest(path)
        _require(before == _record_stat(path), f'Source changed while reading: {path}')
        _require(expected is None or value == expected, f'Source integrity failed: {path}')
        key = str(path)
        if key in self.hashes:
            _require(self.hashes[key] == value and self.stats[key] == before, f'Source changed: {path}')
        self.hashes[key], self.stats[key] = value, before
        return value

    def json(self, path):
        self.remember(path)
        result = json.loads(Path(path).read_text())
        self.remember(path)
        return result

    def verify(self):
        for path, expected in list(self.hashes.items()):
            self.remember(path, expected)


def _manifest_path(root, relative):
    _require(isinstance(relative, str), 'Manifest paths must be strings.')
    name = PurePosixPath(relative)
    _require(bool(relative) and not name.is_absolute() and '..' not in name.parts and '\\' not in relative,
             'Manifest paths must stay inside their source root.')
    path = (root / relative).resolve()
    _require(path.is_relative_to(root) and path != root, 'Manifest path escapes its source root.')
    return path


def _destination(config):
    target = config.output_root
    if target.exists():
        raise FileExistsError('Choose a new versioned output root; existing destinations are preserved.')
    roots = [config.wrist_root, config.gait_run, config.redcap_csv.parent]
    roots += [p for p in (config.fratup_dir, config.gait_metadata_csv.parent if config.gait_metadata_csv else None) if p]
    _require(not any(target == p or p in target.parents or target in p.parents for p in roots),
             'Source and output roots must be separate and nonoverlapping.')


def _read(path):
    return read_sensor_export(path, cohort='BO')


def _prepare(config, config_path=None):
    _destination(config)
    sources = _Sources()
    if config_path is not None:
        sources.remember(config_path)
    proof = sources.json(config.wrist_root / 'sleep_policy_refresh.json')
    _require(proof.get('status') == 'completed' and proof.get('policy') == SLEEP_TIME_SUPPORT_POLICY,
             'Wrist summaries require the current completed sleep-support policy.')
    options = SleepMissingTimeOptions.from_mapping(proof['options'])
    _require(bool(proof.get('outputs_sha256')), 'Missing wrist output hashes.')
    for relative, expected in proof['outputs_sha256'].items():
        sources.remember(_manifest_path(config.wrist_root, relative), expected)
    folder = config.wrist_root / 'aggregation/T0'
    required = [*DOMAIN_FILES.values(), 'sleep_T0_assumptions.csv', 'sleep_T0_aggregation.json', 'sleep_T0_wear_qc.csv',
                *[f'sleep_T0_{method}.csv' for method in config.sleep_methods]]
    for name in required:
        _require(str((folder / name).resolve()) in sources.hashes, f'Unverified wrist export: {name}')
    aggregation = sources.json(folder / 'sleep_T0_aggregation.json')
    _require(aggregation.get('sleep_time_support_policies') == [proof['policy']], 'Mixed sleep support policies.')
    _require(aggregation.get('min_wear_fraction') == .85 and aggregation.get('wear_window') == 'guider',
             'GP sleep assembly requires the reviewed 85% guider-wear aggregation.')
    state = sources.json(config.gait_run / 'run_status.json')
    plan = sources.json(config.gait_run / 'run_plan.json')
    plan_hash = sources.hashes[str(config.gait_run / 'run_plan.json')]
    sources.remember(config.gait_run / 'run_plan.sha256')
    _require((config.gait_run / 'run_plan.sha256').read_text().strip() == plan_hash, 'Gait plan hash mismatch.')
    _require(state.get('status') == 'completed', 'Gait run has not completed.')
    _require(plan['gait_runtime']['gait_policy'] == GAIT_POLICY
             and plan['clock_configuration']['clock_policy'] == CLOCK_POLICY, 'Incompatible gait/clock policy.')
    records = state['recordings']
    _require(bool(records) and all(r['status'] in {'completed', 'skipped'} for r in records),
             'Resolve failed or unfinished gait recordings before assembly.')
    active = [r for r in records if r['status'] == 'completed']
    _require(bool(active), 'No completed gait recordings.')
    keys = [(r['subject'], r['visit'], r['sensor']) for r in records]
    _require(len(set(keys)) == len(keys), 'Duplicate gait recording keys.')
    for row in records:
        _require(isinstance(row['subject'], str) and row['subject'].isdigit()
                 and row['visit'] == 'T0' and row['sensor'] == 'McRoberts', 'Invalid GP T0 recording key.')
    frozen = {(r['subject'], r['visit'], r['sensor']): r for r in plan['recordings']}
    _require(set(frozen) == set(keys) and len(frozen) == len(plan['recordings']), 'Gait inventory/plan mismatch.')
    sources.remember(config.gait_metadata_csv or config.redcap_csv, plan['metadata_sha256'])
    sources.remember(config.redcap_csv)
    sources.remember(config.gait_run / 'aggregation/gait_T0_mean.csv')
    for row in active:
        subject = row['subject']
        folder = config.gait_run / 'silver' / subject / 'T0/McRoberts'
        marker = sources.json(folder / 'full_run_complete.json')
        key = (subject, 'T0', 'McRoberts')
        _require(marker['plan_sha256'] == plan_hash
                 and marker['input_identity'] == row['identity'] == frozen[key]['identity'],
                 'Gait completion does not match the frozen plan.')
        for name in (f'gait/{subject}_day_aggregation.csv', f'gait/{subject}_per_wb.csv',
                     f'gait/{subject}_gait_status.csv', 'gait/gait_manifest.json'):
            sources.remember(_manifest_path(folder, name), marker['outputs'][name])
        manifest = sources.json(folder / 'gait/gait_manifest.json')
        _require(manifest['gait_policy'] == GAIT_POLICY and manifest['time_policy'] == TIME_POLICY
                 and manifest['metadata']['subject'] == subject
                 and manifest['metadata']['orientation_basis'] == 'calibrated_sensor', 'Incompatible gait provenance.')
    # No extra daily tables may enter the glob-based gait aggregator.
    discovered = {p.resolve() for p in (config.gait_run / 'silver').glob('*/T0/McRoberts/gait/*_day_aggregation.csv')}
    expected = {(config.gait_run / 'silver' / r['subject'] / 'T0/McRoberts/gait'
                 / f"{r['subject']}_day_aggregation.csv").resolve() for r in active}
    _require(discovered == expected, 'Unverified or missing gait daily tables.')
    if config.fratup_dir is not None:
        sources.remember(config.fratup_dir / 'fratup_input_BO_T0.csv')
        scores = [p for name in ('result_BO_T0.csv', 'results_BO_T0.csv')
                  if (p := config.fratup_dir / name).is_file()]
        _require(len(scores) == 1, 'Select exactly one BO T0 FRAT-up result file.')
        sources.remember(scores[0])
    wrist = config.wrist_root / 'aggregation/T0'
    domains = {role: _read(wrist / name) for role, name in DOMAIN_FILES.items()}
    sleeps = {method: _read(wrist / f'sleep_T0_{method}.csv') for method in config.sleep_methods}
    candidates = pd.read_csv(wrist / 'sleep_T0_wear_qc.csv', dtype={'subject': 'string', 'visit': 'string'})
    selected, _ = select_sleep_nights(candidates)
    _require('assumed_sleep_seconds' in selected and selected.assumed_sleep_seconds.notna().all(),
             'Missing selected-sleep assumption evidence in nightly tables.')
    sleeps = {method: attach_selected_sleep(frame, aggregate_selected_sleep(selected, frame, method=method))
              for method, frame in sleeps.items()}
    populations = [set(frame.subject) for frame in sleeps.values()]
    _require(all(p == populations[0] for p in populations), 'Mean/median sleep populations differ.')
    report = {'assembly_policy': ASSEMBLY_POLICY, 'scope': 'GP/BO only, T0', 'sleep_selection_policy': NIGHTLY_SLEEP_POLICY,
              'config': {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()},
              'sleep_time_policy': proof['policy'], 'sleep_missing_time': asdict(options),
              'gait_policy': GAIT_POLICY, 'mcroberts_clock_policy': CLOCK_POLICY,
              'source_files_verified': len(sources.hashes),
              'domain_rows': {'sleep': len(next(iter(sleeps.values()))), 'gait': len(active),
                              **{role: len(frame) for role, frame in domains.items()}},
              'gait_skipped_recordings': len(records) - len(active),
              'minimum_domain_days_or_nights': 3, 'signal_processing_executed': False, 'model_inference_executed': False}
    return sources, report, domains, sleeps


def _merge_domains(frames):
    result = frames[0]
    for frame in frames[1:]:
        _require(not set(result).intersection(frame).difference(KEYS), 'Overlapping sensor domain columns.')
        result = result.merge(frame, on=KEYS, how='outer', validate='one_to_one')
    return result.sort_values(KEYS).reset_index(drop=True)


def _write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, na_rep='NaN')


def _assumptions(final, audit, report):
    if 'sleep_selection_policy' in final:
        selected = final[[c for c in final if c in KEYS or c.startswith('sleep_') and not c.startswith('sleep_diary_')]].copy()
        return order_primary_sleep_columns(final), selected
    _require(not audit.duplicated([*KEYS, 'guider_source']).any(), 'Duplicate sleep assumption keys.')
    chosen = final[KEYS + ['sleep_source', 'sleep_n_valid_nights']].merge(
        audit.rename(columns={'guider_source': 'sleep_source'}), on=[*KEYS, 'sleep_source'],
        how='left', validate='one_to_one')
    selected = chosen.sleep_source.notna()
    _require(chosen.loc[selected, 'assumption_metadata_available'].eq(True).all(), 'Missing selected-sleep assumption audit.')
    _require(chosen.loc[selected, 'sleep_time_support_policies'].eq(report['sleep_time_policy']).all(), 'Mixed selected-sleep policies.')
    np.testing.assert_array_equal(chosen.loc[selected, 'sleep_n_valid_nights'], chosen.loc[selected, 'n_wear_valid_nights'])
    out = final.copy()
    options = report['sleep_missing_time']
    out['sleep_time_support_policy'] = pd.Series(report['sleep_time_policy'], index=out.index).where(selected)
    out['sleep_missing_max_seconds'] = pd.Series(float(options['max_seconds']), index=out.index).where(selected)
    out['sleep_missing_assume_sleep'] = pd.Series(options['assume_missing_sleep'], index=out.index, dtype='boolean').where(selected)
    for source, target in [('n_assumed_sleep_nights', 'sleep_n_assumed_sleep_nights'),
                           ('assumed_sleep_minutes_total', 'sleep_assumed_sleep_minutes_total')]:
        out[target] = chosen[source].to_numpy()
    return order_primary_sleep_columns(out), chosen


def _code_identity():
    root = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(root)): _digest(p) for p in sorted(root.rglob('*.py'))}


def assemble_gp_dataset(config: GPAssemblyConfig, *, execute=False, config_path=None):
    """Verify/plan by default; publish atomically only with execute=True.

    This API reads saved tables only. It never invokes a signal-processing or
    prediction pipeline, mutates frozen parents or replaces an existing output.
    """
    sources, report, domains, sleeps = _prepare(config, config_path)
    if not execute:
        sources.verify()
        return {'status': 'planned', **report}
    target = config.output_root
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.gp-assembly-', dir=target.parent) as temp:
        stage = Path(temp) / 'results'
        agg, audits = stage / 'aggregation/T0', stage / 'audits'
        agg.mkdir(parents=True)
        audits.mkdir()
        original = config.wrist_root / 'aggregation/T0'
        for path in sorted(original.iterdir()):
            if path.is_file() and str(path.resolve()) in sources.hashes:
                shutil.copy2(path, agg / path.name)
        selected_nights, choices = select_sleep_nights(pd.read_csv(original / 'sleep_T0_wear_qc.csv', dtype={'subject': 'string', 'visit': 'string'}))
        _write(selected_nights, audits / 'selected_sleep_nights.csv')
        _write(choices, audits / 'sleep_night_selection.csv')
        for method, frame in sleeps.items():
            _write(frame, agg / f'sleep_T0_{method}.csv')
        sleep_metadata = json.loads((agg / 'sleep_T0_aggregation.json').read_text())
        sleep_metadata['sleep_selection_policy'] = NIGHTLY_SLEEP_POLICY
        (agg / 'sleep_T0_aggregation.json').write_text(json.dumps(sleep_metadata, indent=2)+'\n')
        gait_path, _ = write_gait_exports(config.gait_run / 'silver', visit='T0', output_dir=agg,
            allow_legacy_hours=False, min_valid_hours=config.min_gait_wear_hours,
            quality_rule=config.gait_quality, redcap_csv=config.gait_metadata_csv or config.redcap_csv)
        gait = _read(gait_path)
        base_gait = _read(config.gait_run / 'aggregation/gait_T0_mean.csv').set_index(KEYS)
        amount = [c for c in base_gait if c.endswith(('__sum', '__count')) or c in (
            'gait_total_walking_duration_min', 'gait_step_count', 'gait_n_days', 'gait_n_valid_days', 'gait_mean_valid_hours')]
        # A configurable wear threshold intentionally changes amount eligibility.
        if config.min_gait_wear_hours == 16.:
            pd.testing.assert_frame_equal(base_gait[amount].sort_index(), gait.set_index(KEYS)[amount].sort_index(),
                                          check_dtype=False, atol=1e-8, rtol=1e-12)
        (agg / 'gait_T0_aggregation.json').write_text(json.dumps({
            'source_run': str(config.gait_run), 'gait_policy': GAIT_POLICY, 'clock_policy': CLOCK_POLICY,
            'quality_rule': asdict(config.gait_quality), 'min_wear_hours_exclusive': config.min_gait_wear_hours,
            'method': 'Supported means of saved daily values; no gait processing',
        }, indent=2) + '\n')
        clinical_result = process_redcap(config.redcap_csv, cohort='BO', fratup_dir=config.fratup_dir)
        _require(all(str(p.resolve()) in sources.hashes for p in clinical_result.fratup_source_paths), 'Unverified clinical external input.')
        clinical = clinical_result.clinical.merge(clinical_result.followup_wide, on='subject', validate='one_to_one')
        clinical = clinical_result.events[['subject']].drop_duplicates().merge(clinical, on='subject', how='left', validate='one_to_one')
        clinical['group'], clinical['has_redcap'] = 'BO', True
        _write(clinical, audits / 'clinical_GP_T0.csv')
        for name in ('events', 'falls', 'fall_monthly', 'followup_monthly', 'mapping', 'codebook_issues', 'fratup_inputs', 'fratup_import'):
            _write(getattr(clinical_result, name).assign(group='BO'), audits / f'redcap_{name}.csv')
        assumption_audit = pd.read_csv(agg / 'sleep_T0_assumptions.csv', dtype={'subject': 'string', 'visit': 'string'})
        assumption_audit['group'] = 'BO'
        summary, selected_audits, tables = {}, [], {}
        population = set(clinical.subject) | set(gait.subject)
        for frame in [*sleeps.values(), *domains.values()]:
            population.update(frame.subject)
        membership = pd.DataFrame({'subject': sorted(population), 'group': 'BO', 'visit': 'T0'})
        membership['has_redcap'] = membership.subject.isin(clinical.subject)
        for role, frame in {'sleep': next(iter(sleeps.values())), 'gait': gait, **domains}.items():
            membership[f'has_{role.lower()}_export'] = membership.subject.isin(frame.subject)
        _write(membership, audits / 'domain_membership.csv')
        for method, sleep in sleeps.items():
            sensor = _merge_domains([sleep, gait, *domains.values()])
            _write(sensor, agg / f'overall_T0_sleep_{method}.csv')
            before = merge_redcap_with_sensors(clinical, sensor.assign(has_sensors=True), cohort='BO')
            for flag in ('has_redcap', 'has_sensors'):
                before[flag] = before[flag].eq(True).astype(int)
            # Manual participant exclusions in this policy are RA-only; BO has
            # none. The retired HRV masks remain inactive, as in cohort assembly.
            final = apply_analysis_exclusions(before, exclusions=AnalysisExclusions())
            final, selected = _assumptions(final, assumption_audit, report)
            _require(not final.duplicated(KEYS).any() and final[KEYS].notna().all().all(), 'Invalid final participant keys.')
            _require(set(final.subject) == population, 'A participant was lost during assembly.')
            selected['sleep_method'] = method
            selected_audits.append(selected)
            for role in ('HR', 'HRV'):
                for column in domains[role].columns.difference(KEYS):
                    if column in final:
                        pd.testing.assert_series_equal(before[column], final[column])
            tables[method] = final
            suffix = '' if method == 'mean' else '_sleep_median'
            _write(final, stage / 'dataset' / f'fallspredict_bologna_T0{suffix}.csv')
            _write(pd.DataFrame({'variable': final.columns, 'nonmissing_subjects': final.notna().sum().to_numpy(),
                                'total_subjects': len(final)}), audits / f'column_coverage_{method}.csv')
            summary[method] = {'subjects': len(final), 'sensor_subjects': int(final.has_sensors.sum()),
                'clinical_only_subjects': int((final.has_redcap.eq(1) & final.has_sensors.eq(0)).sum()),
                'sensor_only_subjects': int((final.has_redcap.eq(0) & final.has_sensors.eq(1)).sum()),
                'columns': len(final.columns), 'sleep_source_counts': final.sleep_source.fillna('unavailable').value_counts().to_dict()}
        if len(tables) > 1:
            first = next(iter(tables.values()))
            columns = [c for c in first if not c.startswith(('sleep_', 'hdcza_', 'lower_back_'))]
            for frame in list(tables.values())[1:]:
                pd.testing.assert_frame_equal(first[columns], frame[columns])
        _write(pd.concat(selected_audits, ignore_index=True), audits / 'selected_sleep_assumptions.csv')
        sources.verify()
        rows = [{'source_file': p, 'sha256': h, 'size_bytes': sources.stats[p][0], 'mtime_ns': sources.stats[p][1]}
                for p, h in sorted(sources.hashes.items())]
        _write(pd.DataFrame(rows), audits / 'source_files.csv')
        validation = {'status': 'passed', 'variants': summary, 'unique_keys': True,
                      'cardiac_values_unchanged': True, 'source_files_unchanged': True,
                      'signal_processing_executed': False, 'model_inference_executed': False}
        (stage / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
        manifest = {'status': 'completed', **report, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'validation': validation, 'source_files_sha256': sources.hashes, 'source_code_sha256': _code_identity(),
            'packages': {p: metadata.version(p) for p in ('DARE-wearable-pipelines', 'numpy', 'pandas', 'mobgap', 'scipy', 'pyarrow')},
            'manual_policy': 'GP only: existing RA manual masks are not applied; HRV participant masks are retired.',
            'gait_aggregation': 'Existing study aggregation/support on saved bouts; upstream trust_gravity detections retained',
            'outputs_sha256': {str(p.relative_to(stage)): _digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}}
        (stage / 'combined_gp_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        _destination(config)
        stage.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Private TOML with a [gp_assembly] section.')
    parser.add_argument('--run', action='store_true', help='Publish a new versioned dataset; otherwise verify/plan only.')
    args = parser.parse_args()
    config = GPAssemblyConfig.from_toml(args.config)
    report = assemble_gp_dataset(config, execute=args.run, config_path=args.config)
    print(json.dumps({k: v for k, v in report.items() if k not in (
        'source_files_sha256', 'source_code_sha256', 'outputs_sha256')}, indent=2))


if __name__ == '__main__':
    main()
