from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from dare_wearables.wrist.sleep.refresh import refresh_saved_sleep, _hashes


class RefreshTests(TestCase):
    def fixture(self, root):
        folder = root/'900001/T0/Empatica/sleep_circadian';folder.mkdir(parents=True)
        start = pd.Timestamp('2025-03-29T23:00Z');end = start+pd.Timedelta(hours=8)
        pd.DataFrame({'night_id': [1], 'guider_source': ['sleep_diary'], 'guider_start': [start], 'guider_end': [end],
                      'spt_start': [start], 'spt_end': [end], 'spt_found': [True], 'TST': ['0 days 07:55:00'],
                      'WASO': [None], 'n_awakenings': [None]}).to_csv(folder/'sleep_output_all_guiders.csv', index=False)
        pd.DataFrame({'night_id': [1, 1], 'guider_source': ['sleep_diary']*2, 'start': [start, start+pd.Timedelta(hours=4)],
                      'end': [start+pd.Timedelta(hours=4, minutes=-5), end]}).to_csv(folder/'sleep_sib_in_guider_all.csv', index=False)
        pd.DataFrame({'start': [start+pd.Timedelta(hours=1)], 'end': [start+pd.Timedelta(hours=1, seconds=18)]}).to_csv(folder/'sleep_unknown_time.csv', index=False)
        pd.DataFrame({'start_time': [start], 'end_time': [end]}).to_csv(folder/'recording_info.csv', index=False)
        (folder/'unrelated.txt').write_text('preserve verbatim')
        return folder

    def test_refresh_restores_small_gap_metrics_preserves_boundaries_and_original_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);folder = self.fixture(root/'old');before = _hashes(folder)
            report = refresh_saved_sleep(root/'old', root/'new', ['900001'])
            self.assertFalse(report['model_inference_executed'])
            new = root/'new/900001/T0/Empatica/sleep_circadian'
            frame = pd.read_csv(new/'sleep_output_all_guiders.csv')
            self.assertEqual(frame.WASO.iloc[0], '0 days 00:05:00')
            self.assertEqual(frame.time_support_status.iloc[0], 'tolerated_unknown_time')
            self.assertEqual(report['options'], {'max_seconds': 3600., 'max_fraction': None, 'assume_missing_sleep': True})
            self.assertEqual(frame.assumed_sleep_seconds.iloc[0], 18)
            self.assertEqual(pd.to_timedelta(frame.TST.iloc[0]), pd.to_timedelta(frame.observed_tst.iloc[0])+pd.Timedelta(seconds=18))
            self.assertFalse(frame.sleep_missing_fraction_limit_enabled.iloc[0])
            self.assertEqual((new/'unrelated.txt').read_text(), 'preserve verbatim')
            self.assertEqual(_hashes(folder), before)
            with self.assertRaises(FileExistsError):
                refresh_saved_sleep(root/'old', root/'new', ['900001'])

    def test_summary_only_retains_support_and_restores_three_minute_policy_without_copying_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);folder = self.fixture(root/'old')
            start = pd.Timestamp('2025-03-30T00:00Z')
            pd.DataFrame({'start': [start], 'end': [start+pd.Timedelta(seconds=133.33589645)]}).to_csv(
                folder/'sleep_unknown_time.csv', index=False)
            (folder/'sleep_spt_night_epochs.csv').write_text('large immutable source table')
            (folder/'sleep_nonwear_windows.csv').write_text('start,end\n')
            before = _hashes(folder)
            report = refresh_saved_sleep(root/'old', root/'new', ['900001'], summary_only=True)
            new = root/'new/900001/T0/Empatica/sleep_circadian'
            self.assertTrue(report['summary_only'])
            self.assertTrue((new/'sleep_nonwear_windows.csv').is_file())
            self.assertFalse((new/'sleep_spt_night_epochs.csv').exists())
            self.assertFalse((new/'unrelated.txt').exists())
            frame = pd.read_csv(new/'sleep_output_all_guiders.csv')
            self.assertEqual(frame.time_support_status.iloc[0], 'tolerated_unknown_time')
            self.assertTrue(frame.WASO.notna().all())
            self.assertGreater(frame.unknown_time_seconds.iloc[0], 60)
            self.assertLessEqual(frame.unknown_time_seconds.iloc[0], 180)
            self.assertEqual(_hashes(folder), before)

    def test_naive_support_and_missing_evidence_are_rejected_without_partial_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);folder = self.fixture(root/'old')
            gaps = pd.read_csv(folder/'sleep_unknown_time.csv')
            gaps.start = pd.to_datetime(gaps.start).dt.tz_localize(None)
            gaps.to_csv(folder/'sleep_unknown_time.csv', index=False)
            with self.assertRaises(ValueError):
                refresh_saved_sleep(root/'old', root/'new', ['900001'])
            self.assertFalse((root/'new').exists())
            (folder/'sleep_unknown_time.csv').unlink()
            with self.assertRaises(ValueError):
                refresh_saved_sleep(root/'old', root/'new', ['900001'])
            self.assertFalse((root/'new').exists())

    def test_missing_assigned_bouts_are_allowed_only_for_legitimate_no_spt_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);folder = self.fixture(root/'old')
            (folder/'sleep_sib_in_guider_all.csv').unlink()
            with self.assertRaisesRegex(ValueError, 'missing assigned sleep bouts'):
                refresh_saved_sleep(root/'old', root/'rejected', ['900001'], summary_only=True)
            self.assertFalse((root/'rejected').exists())
            table = pd.read_csv(folder/'sleep_output_all_guiders.csv')
            table[['spt_start', 'spt_end', 'TST', 'WASO']] = None
            table['spt_found'] = False
            table.to_csv(folder/'sleep_output_all_guiders.csv', index=False)
            before = _hashes(folder)
            report = refresh_saved_sleep(root/'old', root/'new', ['900001'], summary_only=True)
            frame = pd.read_csv(root/'new/900001/T0/Empatica/sleep_circadian/sleep_output_all_guiders.csv')
            self.assertEqual(frame.time_support_status.iloc[0], 'no_spt')
            self.assertFalse(frame.sleep_gap_metrics_available.iloc[0])
            self.assertTrue(frame.WASO.isna().all())
            self.assertEqual(report['recordings'][0]['assigned_bouts_source'], 'not_required_no_spt')
            self.assertEqual(_hashes(folder), before)

    def test_changed_sources_prevent_publication_and_source_destination_cannot_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);folder = self.fixture(root/'old')
            from dare_wearables.wrist.sleep import refresh
            original = refresh.apply_sleep_time_support
            def change_source(*args, **kwargs):
                out = original(*args, **kwargs);(folder/'unrelated.txt').write_text('changed concurrently');return out
            with patch.object(refresh, 'apply_sleep_time_support', side_effect=change_source), self.assertRaises(ValueError):
                refresh_saved_sleep(root/'old', root/'new', ['900001'])
            self.assertFalse((root/'new').exists())
            with self.assertRaises(ValueError):
                refresh_saved_sleep(root/'old', root/'old/subfolder', ['900001'])
