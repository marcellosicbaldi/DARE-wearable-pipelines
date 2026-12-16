"""Production routing, time contract, uncertainty, environment and output safety."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dare_wearables.lower_back.gait.options import GaitOptions
from dare_wearables.lower_back.gait.production import run_calibrated, run_prepared, probe, worker_environment
from dare_wearables.lower_back.gait.worker import continuous_wear, validate_input


def recording():
    return pd.DataFrame({'acc_x':9.80665, 'acc_y':0., 'acc_z':0., 'gyr_x':0., 'gyr_y':0.,
                         'gyr_z':0., 'wear':True},
        index=pd.date_range('2025-10-26 00:59:55+00:00', periods=1000, freq='10ms'))


def metadata():
    return dict(subject='900001', cohort='HA', sensor_height_m=1., participant_height_m=1.75,
        time_policy='utc-acquisition-v1', orientation_basis='calibrated_sensor',
        acceleration_unit='m/s2', gyroscope_unit='deg/s')


class ProductionContract(unittest.TestCase):
    def test_autumn_fold_remains_distinct_and_continuous(self):
        frame = recording()
        validate_input(frame, metadata())
        self.assertEqual(continuous_wear(frame), [(0, 1000)])
        local = frame.index.tz_convert('Europe/Rome')
        self.assertEqual(local[0].hour, 2)
        self.assertEqual(local[-1].hour, 2)
        self.assertNotEqual(local[0].utcoffset(), local[-1].utcoffset())

    def test_gaps_restarts_and_nonwear_split_support(self):
        frame = recording()
        frame.index = frame.index[:200].append(frame.index[200:] + pd.Timedelta(seconds=10))
        frame['time_segment'] = 0
        frame.iloc[500:, frame.columns.get_loc('time_segment')] = 1
        frame.iloc[350:400, frame.columns.get_loc('wear')] = False
        self.assertEqual(continuous_wear(frame), [(0,200), (200,350), (400,500), (500,1000)])

    def test_invalid_time_unknown_wear_and_corrected_axes_are_rejected(self):
        original = recording()
        for field in ['naive', 'duplicate', 'wear', 'nonfinite', 'rate', 'axes']:
            frame, info = original.copy(), metadata()
            if field == 'naive': frame.index = frame.index.tz_localize(None)
            if field == 'duplicate': frame.index = frame.index[:1].append(frame.index[:-1])
            if field == 'wear':
                frame['wear'] = frame.wear.astype('boolean')
                frame.loc[frame.index[0], 'wear'] = pd.NA
            if field == 'nonfinite': frame.loc[frame.index[0], 'acc_x'] = np.nan
            if field == 'rate': frame.index = pd.date_range(frame.index[0], periods=len(frame), freq='5ms')
            if field == 'axes': info['orientation_basis'] = 'episode_corrected'
            with self.subTest(field=field), self.assertRaises((ValueError, TypeError)):
                validate_input(frame, info)

    def test_episode_corrected_input_never_reaches_worker(self):
        frame = recording()
        frame.attrs['orientation_basis'] = 'episode_corrected'
        with patch('dare_wearables.lower_back.gait.production.probe', side_effect=AssertionError('worker reached')):
            with self.assertRaisesRegex(ValueError, 'before episode correction'):
                run_calibrated(frame, subject='900001', cohort='HA', sensor_height_m=1.,
                               participant_height_m=1.75, save_folder='unused')

    def test_worker_configuration_does_not_fall_back(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'no legacy fallback'):
                GaitOptions().executable()
        with self.assertRaises(ValueError): GaitOptions(engine='full').validate()

    def test_worker_does_not_inherit_study_dependency_path(self):
        with patch.dict(os.environ, {'PYTHONPATH': 'old-study-site-packages'}):
            self.assertNotIn('PYTHONPATH', worker_environment())

    def test_existing_results_are_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root/'prepared.parquet'; recording().to_parquet(source)
            output = root/'gait';output.mkdir();(output/'kept').write_text('keep')
            with self.assertRaisesRegex(ValueError, 'new output'):
                run_prepared(source, metadata(), output)
            self.assertEqual((output/'kept').read_text(), 'keep')

    def test_worker_policy_change_invalidates_frozen_batch(self):
        from dare_wearables.lower_back import batch
        from test_lower_back_full_batch import FullBatchTests
        with tempfile.TemporaryDirectory() as name:
            config = FullBatchTests().config(Path(name))
            run = batch.prepare(config)
            with patch.object(batch, 'gait_runtime', return_value={'changed': True}):
                with self.assertRaisesRegex(ValueError, 'Gait policy or worker environment changed'):
                    batch._plan(run)


@unittest.skipUnless(os.environ.get('DARE_GAIT_TEST_PYTHON'), 'Set the pinned worker interpreter for integration checks')
class WorkerIntegration(unittest.TestCase):
    def test_worker_ignores_shadow_dependencies_next_to_installed_package(self):
        import shutil
        import dare_wearables
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            shutil.copytree(Path(dare_wearables.__file__).parent, root/'dare_wearables')
            for package in ['mobgap', 'pandas']:
                (root/(package+'.py')).write_text('raise RuntimeError("Wrong study dependency imported")\n')
            # Load the bridge from a simulated wheel site-packages directory.
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                'dare_wearables.lower_back.gait.wheel_bridge', root/'dare_wearables/lower_back/gait/production.py')
            bridge = importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
            result = bridge.probe(GaitOptions(worker_python=os.environ['DARE_GAIT_TEST_PYTHON']))
            self.assertEqual(result['scientific_dependencies']['mobgap'], '1.2.0')

    def test_no_walking_and_no_eligible_wear_have_distinct_amounts(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for wear in [True, False]:
                frame = recording();frame['wear'] = wear
                source = root/f'{wear}.parquet';frame.to_parquet(source)
                output = root/f'gait_{wear}'
                run_prepared(source, metadata(), output,
                    options=GaitOptions(worker_python=os.environ['DARE_GAIT_TEST_PYTHON']))
                daily = pd.read_csv(output/'900001_day_aggregation.csv')
                if wear: self.assertEqual(daily.step_count.iloc[0], 0)
                else: self.assertTrue(pd.isna(daily.step_count.iloc[0]))
                manifest = json.loads((output/'gait_manifest.json').read_text())
                self.assertIn('trust_gravity only', manifest['orientation'])
                for kind in ['bouts', 'sequences', 'strides', 'bout_qc']:
                    self.assertIsNotNone(pd.read_parquet(output/f'native/{kind}.parquet').start_time.dt.tz)


if __name__ == '__main__':
    unittest.main()
