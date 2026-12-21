"""Protocol boundaries are acquisition instants, shared before signal analysis."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dare_wearables.common.time import UncertainTimeError
from dare_wearables.wrist.data_io.recording_window import (
    recording_window, clip_signal, clip_intervals,
)


class ProtocolWindowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.folder = self.root / 'input/900001/T0/Empatica'
        self.folder.mkdir(parents=True)
        self.tracker = self.root / 'tracker.xlsx'
        self.write_tracker('2025-03-29')

    def write_tracker(self, date, ids=(900001,)):
        table = pd.DataFrame({'codice pseudo partecipante': ids, 'Data T0 reale': [pd.Timestamp(date)]*len(ids)})
        table.to_excel(self.tracker, sheet_name='Recruitment', startrow=1, index=False)
        return table

    def write_signals(self, actual='2025-03-29 10:00:00+00:00'):
        start = pd.Timestamp(actual)
        end = start + pd.Timedelta(hours=168)
        before = pd.date_range(start.normalize()-pd.Timedelta(days=1), periods=20, freq='s')
        early = pd.date_range(start, periods=100, freq='s')
        late = pd.date_range(end-pd.Timedelta(seconds=100), periods=200, freq='s')
        index = before.append(early).append(late)
        acc = pd.DataFrame({'x': index.asi8/1e9, 'y': 0., 'z': 1.}, index=index)
        temp = pd.DataFrame({'temp': 30.}, index=index)
        ppg = pd.DataFrame({'ppg': np.sin(np.arange(len(index)))}, index=index)
        for name, frame in [('acc', acc), ('temp', temp), ('ppg', ppg)]:
            frame.to_parquet(self.folder / (name+'.parquet'), row_group_size=20)
        return start, end, acc, temp, ppg

    def test_tracker_midnight_then_actual_start_plus_168_elapsed_hours_at_both_dst_changes(self):
        for date, actual, wall_hours in [('2025-03-29', '2025-03-29 10:00+00:00', 169),
                                          ('2025-10-25', '2025-10-25 10:00+00:00', 167)]:
            with self.subTest(date=date):
                self.write_tracker(date)
                start, end, acc, temp, ppg = self.write_signals(actual)
                window = recording_window(self.folder/'acc.parquet', self.tracker)
                self.assertEqual(window.start, start)
                self.assertEqual(window.end, end)
                self.assertEqual(window.end-window.start, pd.Timedelta(hours=168))
                wall = [x.tz_convert('Europe/Rome').tz_localize(None) for x in (start, end)]
                self.assertEqual((wall[1]-wall[0]).total_seconds()/3600, wall_hours)
                for frame in (acc, temp, ppg):
                    result = clip_signal(frame, window)
                    self.assertEqual(result.index[0], start)
                    self.assertNotIn(end, result.index)
                    self.assertEqual(len(result), 200)
                    self.assertGreater(result.index.to_series().diff().max(), pd.Timedelta(days=6))

    def test_missing_duplicate_or_unknown_tracker_dates_raise_without_inventing_a_start(self):
        self.write_signals()
        for ids in [(900002,), (900001, 900001)]:
            self.write_tracker('2025-03-29', ids)
            with self.assertRaises(UncertainTimeError):
                recording_window(self.folder/'acc.parquet', self.tracker)
        with self.assertRaises(FileNotFoundError):
            recording_window(self.folder/'acc.parquet', self.root/'missing.xlsx')

    def test_no_samples_after_tracker_and_naive_acceleration_are_rejected(self):
        self.write_signals()
        self.write_tracker('2026-01-01')
        with self.assertRaises(UncertainTimeError):
            recording_window(self.folder/'acc.parquet', self.tracker)
        self.write_tracker('2025-03-29')
        frame = pd.read_parquet(self.folder/'acc.parquet')
        frame.index = frame.index.tz_localize(None)
        frame.to_parquet(self.folder/'acc.parquet')
        with self.assertRaises(UncertainTimeError):
            recording_window(self.folder/'acc.parquet', self.tracker)

    def test_calibration_only_sees_bounded_acceleration_and_temperature(self):
        from dare_wearables.wrist.circadian import empatica
        start, end, *_ = self.write_signals()
        seen = []
        def calibrate(frame, **kwargs):
            seen.extend(frame['time'].to_list())
            return {'df': frame, 'params': None}
        with patch.object(empatica, 'autocalibrate', side_effect=calibrate):
            _, acc, temp, info = empatica.load_empatica_recording(
                self.folder/'acc.parquet', self.folder/'temp.parquet', self.tracker, parquet_engine='pyarrow')
        self.assertEqual(len(seen), 200)
        self.assertTrue(all(start <= t < end for t in seen))
        self.assertTrue(acc.index.equals(temp.index))
        self.assertEqual(pd.Timestamp(info['recording_window']['end']), end)

    def test_hr_inference_and_aggregation_share_acc_anchor_instead_of_tracker_midnight(self):
        from dare_wearables.wrist.heart_rate.pipeline import run_heart_rate_pipeline
        from dare_wearables.aggregation.heart_rate import aggregate_participant_heart_rate
        start, end, *_ = self.write_signals()
        seen = []
        def inference(**kwargs):
            seen.extend(kwargs['acc'][:, 0])
            return np.array([60.]), np.array([1.]), np.array([[0., 2.]])
        with patch.dict('sys.modules', {'beliefppg': SimpleNamespace(infer_hr_uncertainty=inference)}):
            result = run_heart_rate_pipeline(input_root=self.root/'input', output_root=self.root/'output',
                participant='900001', recruitment_tracker_path=self.tracker, ppg_frequency=1,
                acc_frequency=1, min_good_portion_minutes=.1, min_inference_minutes=.1)
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(all(start.timestamp() <= t < end.timestamp() for t in seen))
        folder = result['output_dir']
        # A usable interval late in the seventh elapsed day must survive aggregation.
        left, right = end-pd.Timedelta(minutes=20), end-pd.Timedelta(minutes=10)
        pd.DataFrame({'hr': 60.}, index=pd.date_range(left, right, freq='2s', inclusive='left')).to_csv(result['output_path'])
        nights = self.root/'nights.csv'
        pd.DataFrame({'night_id': [1], 'spt_start': [left], 'spt_end': [right]}).to_csv(nights, index=False)
        table = aggregate_participant_heart_rate('900001', 'T0', result['output_path'], nights,
            recruitment_tracker=self.write_tracker('2025-03-29'), time_shift_seconds=0, min_usable_minutes=5)
        self.assertEqual(table.median_hr_night.iloc[0], 60.)
        (folder/'recording_window.json').unlink()
        with self.assertRaisesRegex(ValueError, 'ACC-derived'):
            aggregate_participant_heart_rate('900001', 'T0', result['output_path'], nights,
                recruitment_tracker=self.write_tracker('2025-03-29'), time_shift_seconds=0, min_usable_minutes=5)

    def test_interval_clipping_and_metadata_changes_invalidate_policy_identity(self):
        self.write_signals()
        window = recording_window(self.folder/'acc.parquet', self.tracker)
        table = pd.DataFrame({'spt_start': [window.start-pd.Timedelta(hours=1), window.end],
                              'spt_end': [window.start+pd.Timedelta(hours=1), window.end+pd.Timedelta(hours=1)]})
        result = clip_intervals(table, window)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.spt_start.iloc[0], window.start)
        self.assertTrue(result.protocol_window_clipped.iloc[0])
        naive = pd.DataFrame({'spt_start': ['2025-03-29 10:30'], 'spt_end': ['2025-03-29 12:30']})
        self.assertEqual(clip_intervals(naive, window).spt_start.iloc[0], window.start)
        for clock in ('2025-03-30 02:30', '2025-10-26 02:30'):
            with self.assertRaises(UncertainTimeError):
                clip_intervals(pd.DataFrame({'spt_start': [clock], 'spt_end': ['2025-10-27 12:00']}), window)
        old = window.to_dict()
        self.write_tracker('2025-03-30')
        new = recording_window(self.folder/'acc.parquet', self.tracker)
        self.assertNotEqual(old, new.to_dict())

    def test_acc_sqa_receives_only_windowed_signals_and_tracker_changes_invalidate_cache(self):
        from contextlib import ExitStack
        from test_hrv_acc_sqa import AccSqaTests
        from dare_wearables.wrist.heart_rate_variability import paper, pipeline as legacy
        helper = AccSqaTests()
        config, _ = helper.fixture(self.root/'hrv_case')
        sensor = config.input_root/'900001/T0/Empatica'
        for name in ('acc', 'ppg'):
            path = sensor/(name+'.parquet')
            frame = pd.read_parquet(path)
            frame.index = frame.index.tz_convert('UTC')
            before = frame.iloc[:64].copy()
            before.index -= pd.Timedelta(days=1)
            pd.concat([before, frame]).to_parquet(path)
        self.write_tracker('2024-01-01')
        config.recruitment_tracker_path = self.tracker
        calls = []
        def quality(values, times, *args, **kwargs):
            calls.append(len(values))
            self.assertLessEqual(len(values), 360*64)
            return helper.quality(values, times, *args, **kwargs)
        with ExitStack() as stack:
            stack.enter_context(patch.object(paper, 'load_sqa', return_value=(object(), {}, {'synthetic': True})))
            stack.enter_context(patch.object(paper, 'infer_quality', side_effect=quality))
            stack.enter_context(patch.object(legacy, 'detect_bursts', return_value=pd.DataFrame(columns=['start','end'])))
            stack.enter_context(patch.object(legacy, 'MSPTDfast', side_effect=lambda values,sampling_rate:([],np.arange(32,len(values),64))))
            stack.enter_context(patch.object(legacy, 'signal_fixpeaks', return_value=({'ectopic':[], 'missed':[], 'extra':[], 'longshort':[]},None)))
            result = legacy.run_hrv_pipeline_from_config(config)
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(legacy.run_hrv_pipeline_from_config(config)['status'], 'skipped')
            table = self.write_tracker('2024-01-01')
            table['review_note'] = 'updated tracker version'
            table.to_excel(self.tracker, sheet_name='Recruitment', startrow=1, index=False)
            self.assertEqual(legacy.run_hrv_pipeline_from_config(config)['status'], 'completed')
        self.assertEqual(len(calls), 4)

    def test_wav2sleep_uses_same_window_and_keeps_original_diary_epoch_grid(self):
        from fallspredict_gp_pipeline.wrist.sleep_staging import Wav2SleepConfig, build_inventory
        from dare_wearables.wrist.sleep_staging.pipeline import run_batch
        from test_wav2sleep import FakeWorker
        start, end, *_ = self.write_signals()
        diary = self.root/'diary.csv'
        diary_start = start-pd.Timedelta(seconds=7)
        pd.DataFrame({'subject':['900001'], 'visit':['T0'], 'diary_start':[diary_start],
                      'diary_end':[start+pd.Timedelta(seconds=100)]}).to_csv(diary,index=False)
        config = Wav2SleepConfig(self.root/'input', diary, self.root/'wav', self.root/'python', self.root/'model',
            recruitment_tracker_path=self.tracker, sampling_hz=1, min_segment_minutes=.5)
        inventory = build_inventory(config)
        self.assertEqual(inventory.analysis_start.iloc[0], start)
        result = run_batch(inventory, config.to_dict(), worker_factory=FakeWorker, progress=lambda x:None)
        epochs = result.load_predictions()
        self.assertEqual(epochs.epoch_start.min(), start)
        self.assertEqual(epochs.epoch_start.iloc[1], diary_start+pd.Timedelta(seconds=30))
        self.assertEqual(epochs.status.iloc[0], 'partial_protocol_epoch')
        self.assertTrue(pd.isna(epochs.predicted_stage.iloc[0]))
        self.write_tracker('2025-03-30')
        with self.assertRaisesRegex(ValueError, 'tracker changed'):
            result.load_predictions()


if __name__ == '__main__':
    unittest.main()
