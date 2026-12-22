"""Synthetic saved-output assembly, integrity and publication regressions."""
from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from dare_wearables.aggregation import gp_dataset as gp
from dare_wearables.common.output_state import _digest
from test_redcap import baseline


class GPAssemblyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.wrist, self.gait = self.root / 'wrist', self.root / 'gait'
        self.redcap = self.root / 'clinical/clinical.csv'
        self.csv(self.redcap, [baseline('a', '900001'), baseline('b', '900002'), baseline('c', '900003')])
        self.agg = self.wrist / 'aggregation/T0'
        for method, first_tst in [('mean', 400.), ('median', 390.)]:
            self.csv(self.agg / f'sleep_T0_{method}.csv', [
                {'subject': '900001', 'visit': 'T0', 'sleep_diary_n_valid_nights': 3,
                 'sleep_diary_tst_min': first_tst, 'sleep_diary_waso_min': 20., 'sleep_diary_spt_duration_min': first_tst + 20,
                 'hdcza_n_valid_nights': 4, 'hdcza_tst_min': 410., 'hdcza_waso_min': 15.},
                {'subject': '900002', 'visit': 'T0', 'sleep_diary_n_valid_nights': 2,
                 'sleep_diary_tst_min': 300., 'sleep_diary_waso_min': 30., 'hdcza_n_valid_nights': 3,
                 'hdcza_tst_min': 420., 'hdcza_waso_min': 25.}])
        self.csv(self.agg / 'beliefppg_hr_T0_median.csv', [
            {'subject': '900001', 'visit': 'T0', 'median_hr_day': 70., 'median_hr_night': 60.,
             'hr_n_valid_days': 3, 'hr_n_valid_nights': 3}])
        self.csv(self.agg / 'hrv_T0_median.csv', [
            {'subject': '900001', 'visit': 'T0', 'hrv_rmssd': 50., 'hrv_n_valid_nights': 3,
             'hrv_rmssd_n_valid_nights': 3}])
        self.csv(self.agg / 'activity_intensity_T0.csv', [
            {'subject': '900001', 'visit': 'T0', 'activity_test': 8., 'activity_n_valid_days': 3}])
        assumptions = []
        for subject, guider, nights in [('900001', 'sleep_diary', 3), ('900001', 'HDCZA', 4),
                                        ('900002', 'sleep_diary', 2), ('900002', 'HDCZA', 3)]:
            assumptions.append({'subject': subject, 'visit': 'T0', 'guider_source': guider,
                'n_wear_valid_nights': nights, 'n_assumed_sleep_nights': 1,
                'assumed_sleep_minutes_total': 1., 'assumption_metadata_available': True,
                'sleep_time_support_policies': gp.SLEEP_TIME_SUPPORT_POLICY})
        self.csv(self.agg / 'sleep_T0_assumptions.csv', assumptions)
        nightly = []
        for subject, diary_count in [('900001', 3), ('900002', 2)]:
            for day in range(1, 5 if subject == '900001' else 4):
                for source in (['sleep_diary', 'HDCZA'] if day <= diary_count else ['HDCZA']):
                    start = pd.Timestamp(f'2025-01-0{day} 22:00Z')
                    tst = [380, 390, 430, 400][day-1] if subject == '900001' else (300 if source == 'sleep_diary' else 420)
                    nightly.append(dict(subject=subject, visit='T0', guider_source=source,
                        spt_start=start, spt_end=start+pd.Timedelta(hours=8), guider_start=start,
                        guider_end=start+pd.Timedelta(hours=8), TST=pd.Timedelta(minutes=tst),
                        WASO=pd.Timedelta(minutes=20), spt_found=True, sleep_wear_valid=True,
                        assumed_sleep_seconds=60 if day==1 else 0,
                        sleep_time_support_policy=gp.SLEEP_TIME_SUPPORT_POLICY,
                        sleep_missing_max_seconds=3600., sleep_missing_assume_sleep=True))
        self.csv(self.agg / 'sleep_T0_wear_qc.csv', nightly)
        self.json(self.agg / 'sleep_T0_aggregation.json', {'sleep_time_support_policies': [gp.SLEEP_TIME_SUPPORT_POLICY],
                                                        'min_wear_fraction': .85, 'wear_window': 'guider'})
        self.wrist_manifest()
        record = {'subject': '900001', 'visit': 'T0', 'sensor': 'McRoberts', 'identity': 'frozen-input', 'status': 'completed'}
        plan = {'recordings': [record], 'gait_runtime': {'gait_policy': gp.GAIT_POLICY},
                'clock_configuration': {'clock_policy': gp.CLOCK_POLICY}, 'metadata_sha256': _digest(self.redcap)}
        self.json(self.gait / 'run_plan.json', plan)
        self.json(self.gait / 'run_status.json', {'status': 'completed', 'recordings': [record]})
        (self.gait / 'run_plan.sha256').write_text(_digest(self.gait / 'run_plan.json'))
        self.folder = self.gait / 'silver/900001/T0/McRoberts'
        self.daily = self.folder / 'gait/900001_day_aggregation.csv'
        self.csv(self.daily, [{'day': n, 'hours': 24., 'nonwear_time_minutes': 0.,
                               'processing_status': 'completed', 'step_count': 100.} for n in (1, 2, 3)])
        self.csv(self.folder / 'gait/900001_per_wb.csv', [{'day': 1, 'start': 0, 'end': 10}])
        self.csv(self.folder / 'gait/900001_gait_status.csv', [{'status': 'completed'}])
        self.json(self.folder / 'gait/gait_manifest.json', {'gait_policy': gp.GAIT_POLICY, 'time_policy': gp.TIME_POLICY,
                  'metadata': {'subject': '900001', 'orientation_basis': 'calibrated_sensor'}})
        self.json(self.folder / 'full_run_complete.json', {'plan_sha256': _digest(self.gait / 'run_plan.json'),
                  'input_identity': 'frozen-input',
                  'outputs': {str(p.relative_to(self.folder)): _digest(p) for p in (self.folder / 'gait').iterdir()}})
        self.csv(self.gait / 'aggregation/gait_T0_mean.csv', [{'subject': '900001', 'visit': 'T0',
            'gait_n_days': 3, 'gait_n_valid_days': 3, 'gait_mean_valid_hours': 24., 'gait_step_count': 100.}])
        self.config = gp.GPAssemblyConfig(self.wrist, self.gait, self.redcap, self.root / 'new-dataset')

    def csv(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def wrist_manifest(self):
        self.json(self.wrist / 'sleep_policy_refresh.json', {'status': 'completed', 'policy': gp.SLEEP_TIME_SUPPORT_POLICY,
            'options': {'max_seconds': 3600., 'max_fraction': None, 'assume_missing_sleep': True},
            'outputs_sha256': {str(p.relative_to(self.wrist)): _digest(p) for p in self.agg.iterdir()}})

    def test_end_to_end_preserves_population_cardio_eligibility_and_alternatives(self):
        sources = {p: p.read_bytes() for root in (self.wrist, self.gait) for p in root.rglob('*') if p.is_file()}
        with patch.object(gp, 'write_gait_exports', wraps=gp.write_gait_exports) as gait_writer:
            report = gp.assemble_gp_dataset(self.config, execute=True)
        self.assertEqual(gait_writer.call_count, 1)
        self.assertFalse(report['model_inference_executed'])
        self.assertEqual(report['validation']['variants']['mean']['subjects'], 3)
        outputs = {}
        for method, suffix, tst in [('mean', '', 400.), ('median', '_sleep_median', 395.)]:
            data = pd.read_csv(self.config.output_root / f'dataset/fallspredict_bologna_T0{suffix}.csv', dtype={'subject': str}).set_index('subject')
            outputs[method] = data
            self.assertEqual(data.loc['900001', 'sleep_tst_min'], tst)
            self.assertEqual(data.loc['900001', 'sleep_source'], 'mixed')
            self.assertEqual(data.loc['900002', 'sleep_source'], 'mixed')
            self.assertTrue(pd.isna(data.loc['900002', 'sleep_diary_tst_min']))
            self.assertEqual(data.loc['900001', 'median_hr_night'], 60.)
            self.assertEqual(data.loc['900001', 'hrv_rmssd'], 50.)
            self.assertEqual(data.loc['900001', 'gait_step_count'], 100.)
            self.assertTrue(pd.isna(data.loc['900002', 'median_hr_night']))
            self.assertEqual(data.loc['900003', 'has_sensors'], 0)
            self.assertTrue(pd.isna(data.loc['900003', 'sleep_missing_assume_sleep']))
            self.assertEqual(data.loc['900001', 'sleep_assumed_sleep_minutes_total'], 1.)
        self.assertEqual(list(outputs['mean']), list(outputs['median']))
        for relative, expected in report['outputs_sha256'].items():
            self.assertEqual(_digest(self.config.output_root / relative), expected)
        for path, content in sources.items():
            self.assertEqual(path.read_bytes(), content)

    def test_plan_is_read_only_and_does_not_invoke_gait_or_clinical(self):
        with patch.object(gp, 'write_gait_exports') as gait, patch.object(gp, 'process_redcap') as clinical:
            report = gp.assemble_gp_dataset(self.config)
        self.assertEqual(report['status'], 'planned')
        gait.assert_not_called(); clinical.assert_not_called()
        self.assertFalse(self.config.output_root.exists())

    def test_single_sleep_alternative(self):
        config = replace(self.config, sleep_methods=('median',))
        gp.assemble_gp_dataset(config, execute=True)
        self.assertFalse((config.output_root / 'dataset/fallspredict_bologna_T0.csv').exists())
        self.assertTrue((config.output_root / 'dataset/fallspredict_bologna_T0_sleep_median.csv').is_file())

    def test_tampered_wrist_and_gait_inputs_are_rejected(self):
        for path in (self.agg / 'sleep_T0_mean.csv', self.daily):
            original = path.read_bytes();path.write_bytes(original + b'\n')
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, 'integrity'):
                gp.assemble_gp_dataset(self.config, execute=True)
            path.write_bytes(original)
        self.assertFalse(self.config.output_root.exists())

    def test_manifest_path_escape_is_rejected(self):
        proof = self.wrist / 'sleep_policy_refresh.json'
        data = json.loads(proof.read_text());data['outputs_sha256']['../elsewhere'] = 'bad'
        self.json(proof, data)
        with self.assertRaisesRegex(ValueError, 'paths|escapes'):
            gp.assemble_gp_dataset(self.config)

    def test_stale_extra_daily_table_cannot_enter_aggregation(self):
        self.daily.with_name('extra_day_aggregation.csv').write_bytes(self.daily.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Unverified or missing gait daily'):
            gp.assemble_gp_dataset(self.config)

    def test_existing_or_overlapping_output_is_rejected_without_writes(self):
        for target in (self.wrist / 'nested', self.gait / 'nested', self.root, self.redcap.parent / 'nested'):
            with self.subTest(target=target), self.assertRaises((ValueError, FileExistsError)):
                gp.assemble_gp_dataset(replace(self.config, output_root=target), execute=True)
        self.config.output_root.mkdir()
        keep = self.config.output_root / 'keep';keep.write_text('existing')
        with self.assertRaises(FileExistsError):gp.assemble_gp_dataset(self.config, execute=True)
        self.assertEqual(keep.read_text(), 'existing')

    def test_failure_after_writes_is_atomic(self):
        with patch.object(gp, 'process_redcap', side_effect=ValueError('clinical failure')):
            with self.assertRaisesRegex(ValueError, 'clinical failure'):
                gp.assemble_gp_dataset(self.config, execute=True)
        self.assertFalse(self.config.output_root.exists())
        self.assertEqual(list(self.root.glob('.gp-assembly-*')), [])

    def test_source_change_during_assembly_prevents_publication(self):
        real = gp.process_redcap
        def changed(*args, **kwargs):
            result = real(*args, **kwargs)
            self.daily.write_bytes(self.daily.read_bytes() + b'\n')
            return result
        with patch.object(gp, 'process_redcap', side_effect=changed), self.assertRaisesRegex(ValueError, 'changed|integrity'):
            gp.assemble_gp_dataset(self.config, execute=True)
        self.assertFalse(self.config.output_root.exists())

    def test_config_paths_are_relative_to_config_not_working_directory(self):
        path = self.root / 'settings/config.toml';path.parent.mkdir()
        path.write_text('[gp_assembly]\nwrist_root="../wrist"\ngait_run="../gait"\n'
                        'redcap_csv="../clinical/clinical.csv"\noutput_root="../result"\n')
        config = gp.GPAssemblyConfig.from_toml(path)
        self.assertEqual(config.wrist_root, self.wrist)
        self.assertEqual(config.output_root, self.root / 'result')
        path.write_text(path.read_text()+'typo=true\n')
        with self.assertRaisesRegex(ValueError, 'Unknown'):gp.GPAssemblyConfig.from_toml(path)

    def test_gait_completion_policy_and_metadata_mismatches_are_rejected(self):
        state = self.gait / 'run_status.json';original = state.read_text()
        data = json.loads(original);data['recordings'][0]['status'] = 'failed';self.json(state, data)
        with self.assertRaisesRegex(ValueError, 'unfinished'):gp.assemble_gp_dataset(self.config)
        state.write_text(original)
        self.redcap.write_text(self.redcap.read_text()+'\n')
        with self.assertRaisesRegex(ValueError, 'integrity'):gp.assemble_gp_dataset(self.config)

    def test_mean_median_population_mismatch_is_rejected(self):
        path = self.agg / 'sleep_T0_median.csv'
        frame = pd.read_csv(path);frame.iloc[:1].to_csv(path, index=False);self.wrist_manifest()
        with self.assertRaisesRegex(ValueError, 'populations differ'):gp.assemble_gp_dataset(self.config)

    def test_missing_assumption_evidence_is_not_silently_zero(self):
        path = self.agg / 'sleep_T0_wear_qc.csv'
        frame = pd.read_csv(path);frame['assumed_sleep_seconds'] = float('nan')
        frame.to_csv(path, index=False);self.wrist_manifest()
        with self.assertRaisesRegex(ValueError, 'assumption evidence'):
            gp.assemble_gp_dataset(self.config, execute=True)
        self.assertFalse(self.config.output_root.exists())

    def test_invalid_configuration_values(self):
        for changes in [{'sleep_methods': ()}, {'sleep_methods': ('mean', 'mean')},
                        {'sleep_methods': ('both',)}, {'min_gait_wear_hours': float('nan')},
                        {'min_gait_wear_hours': True}, {'gait_quality': {'min_days': 2}}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):replace(self.config, **changes)


if __name__ == '__main__':
    unittest.main()
