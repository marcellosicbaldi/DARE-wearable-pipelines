"""Bounded missing time must not erase a largely observed night."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from dare_wearables.wrist.sleep.sleep_functions import sleep_metrics
from dare_wearables.wrist.sleep.time_support import apply_sleep_time_support, SleepMissingTimeOptions


class MissingTimeTests(TestCase):
    def fixture(self, *, start='2025-03-29T23:00Z', duration=8*3600):
        left = pd.Timestamp(start);right = left+pd.Timedelta(seconds=duration)
        bouts = pd.DataFrame({'night_id': [1, 1], 'start': [left, left+pd.Timedelta(seconds=duration/2)],
                              'end': [left+pd.Timedelta(seconds=duration/2-300), right]})
        bouts['duration'] = bouts.end-bouts.start
        table = sleep_metrics(pd.DataFrame({'night_id': [1], 'start': [left], 'end': [right]}), bouts)
        table['guider_source'] = 'sleep_diary'
        return left, right, bouts, table

    def gaps(self, left, intervals):
        return pd.DataFrame({'start': [left+pd.Timedelta(seconds=a) for a, b in intervals],
                             'end': [left+pd.Timedelta(seconds=b) for a, b in intervals]})

    def test_short_missing_time_keeps_metrics_and_does_not_count_unknown_as_sleep_or_wake(self):
        left, right, bouts, table = self.fixture()
        # 18 s inside sleep, 2 s between sleep bouts.
        out = apply_sleep_time_support(table, self.gaps(left, [(100, 118), (14200, 14202)]), sleep_bouts=bouts,
                                       options={'max_seconds': 180, 'assume_missing_sleep': False}).iloc[0]
        self.assertEqual(out.unknown_time_seconds, 20)
        self.assertEqual(out.time_support_status, 'tolerated_unknown_time')
        self.assertTrue(out.sleep_gap_metrics_available)
        self.assertEqual(out.TST, table.TST.iloc[0]-pd.Timedelta(seconds=18))
        self.assertEqual(out.WASO, pd.Timedelta(seconds=298))
        self.assertEqual(out.n_awakenings, 1)
        self.assertEqual(out.TST+out.WASO+pd.Timedelta(seconds=20), right-left)
        self.assertEqual(out.TST_upper_bound-out.TST_lower_bound, pd.Timedelta(seconds=20))
        self.assertTrue(np.isfinite(out.sleep_efficiency))

    def test_one_hour_missing_as_sleep_is_inclusive_cumulative_and_has_no_percentage_limit(self):
        self.assertEqual(SleepMissingTimeOptions().max_seconds, 3600)
        self.assertIsNone(SleepMissingTimeOptions().max_fraction)
        self.assertTrue(SleepMissingTimeOptions().assume_missing_sleep)
        left, right, bouts, table = self.fixture()
        for seconds, allowed in [(96.49198151, True), (2327.4507637, True),
                                 (3600, True), (3600.000000001, False)]:
            with self.subTest(seconds=seconds):
                unknown = pd.DataFrame({'start': [left+pd.Timedelta(seconds=100)],
                                        'end': [left+pd.Timedelta(seconds=100)+pd.Timedelta(seconds=seconds)]})
                out = apply_sleep_time_support(table, unknown, sleep_bouts=bouts).iloc[0]
                self.assertEqual(out.sleep_gap_metrics_available, allowed)
                self.assertEqual(pd.notna(out.WASO), allowed)
                self.assertFalse(out.sleep_missing_fraction_limit_enabled)
                self.assertIsNone(out.sleep_missing_max_fraction)
                self.assertAlmostEqual(out.unknown_time_fraction, seconds/28800)
                self.assertEqual(out.assumed_sleep_seconds, seconds if allowed else 0)
                if allowed:
                    self.assertEqual(out.TST, out.observed_tst+pd.Timedelta(seconds=seconds))
                    self.assertEqual(out.TST+out.WASO, right-left)
                    self.assertEqual(out.sleep_point_estimate_basis, 'missing_as_sleep')
                else:
                    self.assertEqual(out.TST, out.observed_tst)
                    self.assertEqual(out.sleep_point_estimate_basis, 'observed_only')
        # A total above one hour fails even when every individual gap is shorter.
        gaps = self.gaps(left, [(100, 2000), (5000, 6900)])
        out = apply_sleep_time_support(table, gaps, sleep_bouts=bouts).iloc[0]
        self.assertEqual(out.unknown_time_seconds, 3800)
        self.assertFalse(out.sleep_gap_metrics_available)

    def test_missing_sleep_and_wake_are_assumed_sleep_only_in_the_summary_partition(self):
        left, right, bouts, table = self.fixture()
        before, original_bouts = table.copy(deep=True), bouts.copy(deep=True)
        # A 20-second sleep gap and 60 seconds inside the 300-second wake gap.
        gaps = self.gaps(left, [(100, 120), (14200, 14260)])
        out = apply_sleep_time_support(table, gaps, sleep_bouts=bouts).iloc[0]
        self.assertEqual(out.observed_tst, table.TST.iloc[0]-pd.Timedelta(seconds=20))
        self.assertEqual(out.observed_wake, pd.Timedelta(seconds=240))
        self.assertEqual(out.assumed_sleep_seconds, 80)
        self.assertEqual(out.TST, out.observed_tst+pd.Timedelta(seconds=80))
        self.assertEqual(out.WASO, out.observed_wake)
        self.assertEqual(out.TST+out.WASO, right-left)
        self.assertEqual(out.observed_n_awakenings, 1)
        self.assertEqual(out.n_awakenings, 2)  # Assumed sleep splits the wake run.
        self.assertEqual(out.max_wake_gap, pd.Timedelta(seconds=140))
        self.assertEqual(out.TST_upper_bound, out.TST)
        self.assertEqual(out.WASO_lower_bound, out.WASO)
        self.assertAlmostEqual(out.sleep_efficiency, out.TST/(right-left))
        pd.testing.assert_frame_equal(table, before)
        pd.testing.assert_frame_equal(bouts, original_bouts)

    def test_no_percentage_cap_and_both_autumn_occurrences_use_elapsed_utc(self):
        for start in ('2025-03-30T00:00Z', '2025-10-26T00:00Z'):
            left, right, bouts, table = self.fixture(start=start, duration=1200)
            out = apply_sleep_time_support(table, self.gaps(left, [(100, 500)]), sleep_bouts=bouts).iloc[0]
            self.assertGreater(out.unknown_time_fraction, .3)
            self.assertTrue(out.sleep_gap_metrics_available)
            self.assertEqual(out.TST+out.WASO, right-left)
        left, _, bouts, table = self.fixture(start='2025-10-26T00:00Z')
        missing = self.gaps(left, [(600, 660), (4200, 4260)])
        labels = missing.start.dt.tz_convert('Europe/Rome')
        self.assertEqual(labels.iloc[0].hour, labels.iloc[1].hour)
        self.assertNotEqual(labels.iloc[0].utcoffset(), labels.iloc[1].utcoffset())
        out = apply_sleep_time_support(table, missing, sleep_bouts=bouts).iloc[0]
        self.assertEqual(out.assumed_sleep_seconds, 120)
        self.assertEqual(out.unknown_time_n_intervals, 2)

    def test_explicit_legacy_limits_remain_reproducible(self):
        options = {'max_seconds': 60, 'max_fraction': .005, 'assume_missing_sleep': False}
        left, _, bouts, table = self.fixture(duration=12000)  # 60 s is exactly 0.5%.
        for seconds, allowed in [(60, True), (60.000000001, False)]:
            out = apply_sleep_time_support(table, self.gaps(left, [(100, 100+seconds)]), sleep_bouts=bouts, options=options).iloc[0]
            self.assertEqual(out.sleep_gap_metrics_available, allowed)
            self.assertEqual(pd.notna(out.WASO), allowed)
        # A small absolute gap can still be excessive in a short window.
        left, _, bouts, table = self.fixture(duration=1200)
        out = apply_sleep_time_support(table, self.gaps(left, [(100, 107)]), sleep_bouts=bouts, options=options).iloc[0]
        self.assertFalse(out.sleep_gap_metrics_available)
        # Conversely, a long night cannot override the absolute 60-s cap.
        left, _, bouts, table = self.fixture(duration=24*3600)
        self.assertFalse(apply_sleep_time_support(table, self.gaps(left, [(100, 161)]), sleep_bouts=bouts, options=options).sleep_gap_metrics_available.iloc[0])

    def test_union_clipping_and_unknown_only_gap_do_not_invent_an_awakening(self):
        left, _, bouts, table = self.fixture()
        # Custom policy solely to test removal of an entirely unobserved wake gap.
        unknown = self.gaps(left, [(14100, 14400), (14200, 14300), (-100, 0), (28800, 28900)])
        out = apply_sleep_time_support(table, unknown, sleep_bouts=bouts,
            options={'max_seconds': 300, 'max_fraction': .02}).iloc[0]
        self.assertEqual(out.unknown_time_seconds, 300)
        self.assertEqual(out.unknown_time_n_intervals, 1)
        self.assertEqual(out.WASO, pd.Timedelta(0))
        self.assertEqual(out.n_awakenings, 0)

    def test_large_gaps_remain_unknown_and_observed_duration_bounds_are_retained(self):
        left, right, bouts, table = self.fixture()
        out = apply_sleep_time_support(table, self.gaps(left, [(100, 3701)]), sleep_bouts=bouts).iloc[0]
        self.assertEqual(out.time_support_status, 'incomplete_unknown_time')
        self.assertTrue(pd.isna(out.WASO))
        self.assertTrue(pd.isna(out.n_awakenings))
        self.assertTrue(pd.isna(out.sleep_efficiency))
        self.assertEqual(out.observed_time_seconds, 7*3600-1)
        self.assertTrue(pd.notna(out.observed_tst))
        self.assertEqual(out.WASO_upper_bound-out.WASO_lower_bound, pd.Timedelta(hours=1, seconds=1))
        self.assertEqual(out.assumed_sleep_seconds, 0)

    def test_fully_observed_metrics_are_unchanged_and_unknown_remains_audited(self):
        for start in ('2025-03-30T00:00Z', '2025-10-26T00:00Z'):
            left, right, bouts, table = self.fixture(start=start)
            original = table.copy(deep=True)
            out = apply_sleep_time_support(table, self.gaps(left, []), sleep_bouts=bouts)
            for col in table:
                pd.testing.assert_series_equal(out[col], table[col], check_dtype=False)
            self.assertEqual(out.observed_time_seconds.iloc[0], 8*3600)
            pd.testing.assert_frame_equal(table, original)

    def test_sleepnet_unscored_epochs_and_raw_gaps_are_unioned_without_double_subtraction(self):
        left = pd.Timestamp('2025-10-26T00:00Z')
        starts = pd.date_range(left, periods=960, freq='30s')
        epochs = pd.DataFrame({'start': starts, 'end': starts+pd.Timedelta(seconds=30), 'raw_label': 1.})
        epochs.loc[100:109, 'raw_label'] = 0.
        epochs.loc[101, 'raw_label'] = np.nan
        _, _, bouts, table = self.fixture(start=left)
        raw = self.gaps(left, [(3030, 3060), (4000, 4001)])
        policy = {'max_seconds': 180, 'assume_missing_sleep': False}
        out = apply_sleep_time_support(table, raw, scored_epochs=epochs, options=policy).iloc[0]
        self.assertEqual(out.unknown_time_seconds, 31)
        self.assertEqual(out.TST, pd.Timedelta(seconds=28500-1))
        self.assertEqual(out.WASO, pd.Timedelta(seconds=270))
        self.assertEqual(out.n_awakenings, 1)
        self.assertEqual(out.TST+out.WASO+pd.Timedelta(seconds=31), pd.Timedelta(hours=8))
        epochs.loc[110:115, 'raw_label'] = np.nan
        self.assertFalse(apply_sleep_time_support(table, raw, scored_epochs=epochs, options=policy).sleep_gap_metrics_available.iloc[0])

    def test_sleepnet_assumption_retains_raw_labels_and_observed_coverage(self):
        left, right, _, table = self.fixture(start='2025-10-26T00:00Z')
        starts = pd.date_range(left, periods=960, freq='30s')
        epochs = pd.DataFrame({'start': starts, 'end': starts+pd.Timedelta(seconds=30), 'raw_label': 1.})
        epochs.loc[100:109, 'raw_label'] = 0.
        epochs.loc[101:102, 'raw_label'] = np.nan
        original = epochs.copy(deep=True)
        table['prediction_coverage_fraction'] = 1.
        table['sleep_metrics_basis'] = 'scored_epochs'
        out = apply_sleep_time_support(table, self.gaps(left, [(3030, 3090), (4000, 4001)]), scored_epochs=epochs).iloc[0]
        self.assertEqual(out.assumed_sleep_seconds, 61)
        self.assertEqual(out.TST, out.observed_tst+pd.Timedelta(seconds=61))
        self.assertEqual(out.TST+out.WASO, right-left)
        self.assertEqual(out.WASO, pd.Timedelta(seconds=240))
        self.assertEqual(out.n_awakenings, 2)
        self.assertLess(out.prediction_coverage_fraction, 1)
        self.assertFalse(out.sleep_metrics_complete)
        self.assertEqual(out.sleep_metrics_basis, 'scored_epochs_with_assumed_sleep')
        pd.testing.assert_frame_equal(epochs, original)

    def test_no_spt_and_invalid_policy_or_intervals_fail_explicitly(self):
        left, _, bouts, table = self.fixture()
        for options in ({'max_seconds': -1}, {'max_seconds': np.inf}, {'max_fraction': np.nan},
                        {'max_fraction': -1}, {'max_fraction': 2}, {'max_seconds': True},
                        {'assume_missing_sleep': 'false'}, {'assume_missing_sleep': 1}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                SleepMissingTimeOptions.from_mapping(options)
        bad = table.copy();bad[['spt_start', 'spt_end']] = pd.NaT
        out = apply_sleep_time_support(bad, self.gaps(left, [(0, 1)]), sleep_bouts=bouts)
        self.assertEqual(out.time_support_status.iloc[0], 'no_spt')
        self.assertFalse(out.sleep_gap_metrics_available.iloc[0])
        with self.assertRaises(ValueError):
            apply_sleep_time_support(table, self.gaps(left, [(2, 1)]), sleep_bouts=bouts)

    def test_configuration_threads_user_policy_and_changes_comparison_identity(self):
        from fallspredict_gp_pipeline.config import EmpaticaSleepConfig
        from fallspredict_gp_pipeline.wrist import pipeline
        from dare_wearables.wrist.sleep.comparison import ComparisonConfig
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = EmpaticaSleepConfig(root, root/'out', participant='900001',
                                        missing_time=SleepMissingTimeOptions(30, .001))
            with patch.object(pipeline, 'run_sleep_and_circadian_pipeline_gp_from_silver', return_value={}) as run:
                pipeline.run_sleep_and_circadian_from_config(config)
            self.assertEqual(run.call_args.kwargs['missing_time_options'], config.missing_time)
            a = ComparisonConfig(root, root/'a', missing_time={'max_seconds': 30})
            b = ComparisonConfig(root, root/'a')
            from dare_wearables.wrist.sleep import comparison
            from dare_wearables.wrist.sleep.classifier import SleepNetOptions
            inventory = pd.DataFrame({'participant': ['900001'], 'eligible': [True]})
            with patch.object(SleepNetOptions, 'require_runtime'), patch.object(comparison, 'inventory', return_value=inventory):
                run_dir, _ = comparison.create_run(a)
                with self.assertRaisesRegex(ValueError, 'configuration/code changed'):
                    comparison.create_run(b, resume_dir=run_dir)
            path = root/'sleep.toml'
            path.write_text(f'[empatica_sleep]\nsilver_root="{root}"\noutput_root="{root}/out"\n'
                            '[empatica_sleep.missing_time]\nmax_seconds=30\nmax_fraction=0.001\n')
            self.assertEqual(EmpaticaSleepConfig.from_toml(path).missing_time, config.missing_time)
            path.write_text(f'[empatica_sleep]\nsilver_root="{root}"\noutput_root="{root}/out"\n'
                            '[empatica_sleep.missing_time]\nmax_seconds=180\n')
            current = EmpaticaSleepConfig.from_toml(path).missing_time
            self.assertEqual(current, SleepMissingTimeOptions(180, None, True))
            self.assertIsNone(ComparisonConfig(root, root/'comparison').missing_time.max_fraction)
