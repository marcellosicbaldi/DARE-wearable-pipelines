"""Fixed-window metrics from saved labels: no model or participant inference."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from dare_wearables.wrist.sleep.common_spt import sleepnet_metrics_in_fixed_spt, recalculate_common_spt
from dare_wearables.wrist.sleep.comparison import ComparisonConfig, _nightly
from dare_wearables.wrist.sleep.sleep_functions import compute_sleep_from_guider


def labels(values):
    starts = pd.date_range('2024-01-01 22:00', periods=len(values), freq='30s')
    return pd.DataFrame(dict(start=starts, end=starts+pd.Timedelta(seconds=30),
                             raw_label=pd.array(values, dtype='Int16')))


def window(data):
    return pd.DataFrame(dict(night_id=[1], spt_start=[data.start.min()], spt_end=[data.end.max()],
                             guider_start=[data.start.min()], guider_end=[data.end.max()]))


class FixedSPTTests(unittest.TestCase):
    def test_short_sleep_counts_with_fixed_edges_and_separate_edge_wake(self):
        data = labels([0, 1, 1, 0, 1, 0])
        out = sleepnet_metrics_in_fixed_spt(window(data), data).iloc[0]
        self.assertEqual(out.spt_start, data.start.min())
        self.assertEqual(out.spt_end, data.end.max())
        self.assertTrue(out.sleep_metrics_available)
        self.assertFalse(out.sleepnet_boundary_rule_applied)
        self.assertEqual(out.TST, pd.Timedelta(minutes=1.5))
        self.assertEqual(out.wake_in_spt, pd.Timedelta(minutes=1.5))
        self.assertEqual(out.WASO, pd.Timedelta(seconds=30))
        self.assertEqual(out.pre_sleep_wake, pd.Timedelta(seconds=30))
        self.assertEqual(out.post_sleep_wake, pd.Timedelta(seconds=30))
        self.assertEqual(out.n_awakenings, 1)
        self.assertEqual(out.n_bouts, 2)
        self.assertEqual(out.longest_bout, pd.Timedelta(minutes=1))
        self.assertEqual(out.first_sleep_latency_min, .5)
        self.assertEqual(out.sleep_efficiency, .5)

    def test_all_wake_has_zero_tst_and_efficiency_without_any_sleep_anchor(self):
        data = labels([0]*20)
        out = sleepnet_metrics_in_fixed_spt(window(data), data).iloc[0]
        self.assertTrue(out.spt_found)
        self.assertTrue(out.sleep_metrics_available)
        self.assertEqual(out.TST, pd.Timedelta(0))
        self.assertEqual(out.sleep_efficiency, 0)
        self.assertEqual(out.wake_in_spt, pd.Timedelta(minutes=10))
        self.assertEqual(out.longest_bout, pd.Timedelta(0))
        self.assertTrue(pd.isna(out.WASO))
        self.assertTrue(pd.isna(out.sleep_onset_proxy))
        self.assertTrue(pd.isna(out.fragmentation_awakenings_per_hour_tst))

    def test_unknown_breaks_runs_and_does_not_create_wake_or_awakening(self):
        data = labels([1, pd.NA, 0, 1, 0, 1])
        out = sleepnet_metrics_in_fixed_spt(window(data), data).iloc[0]
        self.assertTrue(out.sleep_metrics_available)
        self.assertFalse(out.sleep_metrics_complete)
        self.assertEqual(out.unscored_dur_in_spt, pd.Timedelta(seconds=30))
        self.assertEqual(out.TST, pd.Timedelta(minutes=1.5))
        self.assertEqual(out.wake_in_spt, pd.Timedelta(minutes=1))
        self.assertEqual(out.WASO, pd.Timedelta(minutes=1))
        self.assertEqual(out.n_awakenings, 1)
        self.assertAlmostEqual(out.prediction_coverage_fraction, 5/6)
        self.assertEqual(out.longest_bout, pd.Timedelta(seconds=30))

    def test_all_unknown_is_unavailable_not_zero_sleep(self):
        data = labels([pd.NA]*20)
        out = sleepnet_metrics_in_fixed_spt(window(data), data).iloc[0]
        self.assertFalse(out.sleep_metrics_available)
        self.assertTrue(pd.isna(out.TST))
        self.assertTrue(pd.isna(out.wake_in_spt))
        self.assertEqual(out.sleep_metrics_status, 'no_scored_epochs')
        self.assertEqual(out.prediction_coverage_fraction, 0)

    def test_partial_unscored_input_edges_keep_common_elapsed_denominator(self):
        data = labels([pd.NA, 1, 1, pd.NA])
        bounds = window(data)
        bounds['spt_start'] += pd.Timedelta(seconds=15)
        bounds['spt_end'] -= pd.Timedelta(seconds=15)
        out = sleepnet_metrics_in_fixed_spt(bounds, data).iloc[0]
        self.assertEqual(out.spt_dur, pd.Timedelta(seconds=90))
        self.assertEqual(out.unscored_dur_in_spt, pd.Timedelta(seconds=30))
        self.assertAlmostEqual(out.sleep_efficiency, 2/3)
        self.assertEqual(out.sleep_efficiency_scored, 1)

    def test_no_vh2015_spt_stays_unavailable(self):
        data = labels([1]*20)
        bounds = window(data)
        bounds[['spt_start', 'spt_end']] = pd.NaT
        out = sleepnet_metrics_in_fixed_spt(bounds, data).iloc[0]
        self.assertFalse(out.spt_found)
        self.assertFalse(out.sleep_metrics_available)
        self.assertEqual(out.sleep_metrics_status, 'no_vh2015_spt')

    def test_overlapping_epochs_are_rejected(self):
        data = labels([1, 1])
        data.loc[1, 'start'] = data.start.iloc[0]
        with self.assertRaisesRegex(ValueError, 'nonoverlapping'):
            sleepnet_metrics_in_fixed_spt(window(data), data)

    def test_duplicate_unscored_wall_clock_placeholders_outside_spt_are_ignored(self):
        data = labels([1]*6)
        bounds = window(data)
        outside = data.iloc[:2].copy()
        outside[['start','end']] -= pd.Timedelta(hours=1)
        outside['raw_label'] = pd.NA
        data = pd.concat([outside, outside, data], ignore_index=True)
        out = sleepnet_metrics_in_fixed_spt(bounds, data).iloc[0]
        self.assertEqual(out.TST, pd.Timedelta(minutes=3))
        self.assertEqual(out.prediction_coverage_fraction, 1)

    def test_recalculation_preserves_baseline_and_original_files_without_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = ComparisonConfig(root, root)
            (root/'manifest.json').write_text(json.dumps(dict(configuration=asdict(config),
                sleepnet_inference_window='vh2015_spt', sleepnet_inference_padding_minutes=0), default=str))
            data = labels([0]*20)
            bounds = window(data)
            bouts = bounds[['spt_start','spt_end']].rename(columns={'spt_start':'start','spt_end':'end'})
            bouts['duration'] = bouts.end-bouts.start
            nw = pd.DataFrame(columns=['start','end'])
            original, _ = compute_sleep_from_guider(bounds, bouts, nw,
                guider_start_col='guider_start', guider_end_col='guider_end')
            original['guider_source'] = 'HDCZA'
            info = dict(start_time=data.start.min(), end_time=data.end.max(), accel_freq_hz=32.)
            vh = _nightly(dict(sleep_output_all_df=original,nonwear_df=nw,info=info),config,'0007')
            folder = root/'subjects/0007'
            (folder/'vh2015').mkdir(parents=True)
            (folder/'sleepnet').mkdir()
            original.to_csv(folder/'vh2015/sleep_output_all_guiders.csv',index=False)
            vh.to_csv(folder/'vh2015_nightly.csv',index=False)
            nw.to_csv(folder/'sleepnet/sleep_nonwear_windows.csv',index=False)
            pd.DataFrame([info]).to_csv(folder/'sleepnet/recording_info.csv',index=False)
            data.to_csv(folder/'sleepnet/sleep_sleepnet_epochs_hdcza.csv',index=False)
            bounds[['spt_start','spt_end']].to_csv(folder/'sleepnet/sleep_sleepnet_inference_windows_hdcza.csv',index=False)
            hashes = {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in folder.rglob('*') if p.is_file()}
            (folder/'complete.json').write_text(json.dumps(hashes))
            pd.DataFrame({'participant':['0007']}).to_csv(root/'paired_nights.csv',index=False)
            before = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
            with patch('dare_wearables.wrist.sleep.sleepnet.run_sleepnet',side_effect=AssertionError('No inference')):
                output, reports = recalculate_common_spt(root)
            self.assertTrue((output/'provenance.json').exists())
            row = reports['paired'].iloc[0]
            self.assertTrue(row.paired_eligible)
            self.assertEqual(row.tst_min_sleepnet, 0)
            self.assertEqual(row.tst_min_vh2015, 10)
            self.assertEqual(row.delta_tst_min, -10)
            self.assertEqual(row.spt_start_sleepnet,row.spt_start_vh2015)
            self.assertTrue(pd.isna(row.waso_min_sleepnet))
            self.assertFalse(json.loads((output/'provenance.json').read_text())['inference_rerun'])
            self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before})


if __name__ == '__main__':
    unittest.main()
