"""Night/participant effects must distinguish summary rules and night support."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1]/"scripts/report_hrv_cohort_differences.py"
spec = importlib.util.spec_from_file_location("hrv_cohort_report", SCRIPT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class CohortReportTests(unittest.TestCase):
    def components(self):
        rows = []
        for day, (old, new, new_median) in enumerate(zip([10., 20., 30., 40.], [12., 22., np.nan, 100.], [11., 21., np.nan, 90.]), 1):
            row = dict(subject="900001", visit="T0", day=day, legacy_day=day, source_night_id=day,
                       sleep_window_source="synthetic", spt_start="2024-01-01", spt_end="2024-01-02",
                       processing_status="completed", processing_error="", old_n_windows=10,
                       old_n_5min_windows=9, new_n_candidates=8, new_n_windows=0 if np.isnan(new) else 7,
                       new_retained_seconds=600., new_retained_fraction=.5, unresolved_ppg_timestamp_samples=0)
            for metric in report.METRICS:
                row[f"old_{metric}_filtered_median"] = old
                row[f"old_{metric}_median"] = old
                row[f"old_{metric}_mean"] = old+1
                row[f"new_{metric}_mean"] = new
                row[f"new_{metric}_median"] = new_median
            rows.append(row)
        return pd.DataFrame(rows)

    def test_actual_and_same_statistic_night_comparisons_are_distinct(self):
        data = self.components()
        actual = report.make_night_comparison(data, "pipeline")
        same = report.make_night_comparison(data, "same_median")
        self.assertEqual(actual.delta_rmssd.iloc[0], 2.)
        self.assertEqual(same.delta_rmssd.iloc[0], 1.)
        self.assertEqual(actual.percent_change_rmssd.iloc[0], 20.)
        self.assertFalse(actual.paired_rmssd.iloc[2])

    def test_participant_minimum_and_matching_nights_are_applied_per_metric(self):
        data = self.components()
        available = report.make_participant_comparison(data, ["900001", "900002"], "T0", "pipeline")
        matched = report.make_participant_comparison(data, ["900001"], "T0", "pipeline", matched_nights=True)
        self.assertEqual(available.old_rmssd.iloc[0], 25.)
        self.assertEqual(available.new_rmssd.iloc[0], 22.)
        self.assertEqual(available.delta_rmssd.iloc[0], -3.)
        self.assertEqual(matched.old_rmssd.iloc[0], 20.)
        self.assertEqual(matched.delta_rmssd.iloc[0], 2.)
        self.assertEqual(available.rmssd_n_lost_nights.iloc[0], 1)
        self.assertTrue(pd.isna(available.new_rmssd.iloc[1]))
        # Different sets of three valid nights do not imply three common nights.
        data.loc[3, "old_rmssd_filtered_median"] = np.nan
        matched = report.make_participant_comparison(data, ["900001"], "T0", "pipeline", matched_nights=True)
        self.assertEqual(matched.rmssd_n_common_nights.iloc[0], 2)
        self.assertFalse(matched.paired_rmssd.iloc[0])
        self.assertTrue(matched.paired_mean_hr.iloc[0])

    def test_distribution_uses_paired_entities_and_signed_differences(self):
        data = report.make_night_comparison(self.components(), "pipeline")
        summary = report.distribution_summary(data, level="night", policy="pipeline", scope="all_available_nights")
        rmssd = next(r for r in summary if r["metric"] == "rmssd")
        self.assertEqual(rmssd["n_paired"], 3)
        self.assertEqual(rmssd["delta_median"], 2.)
        self.assertEqual(rmssd["max_absolute_delta"], 60.)
        self.assertEqual(rmssd["n_old_valid"], 4)
        self.assertEqual(rmssd["n_new_valid"], 3)
        self.assertEqual(rmssd["n_lost"], 1)

    def test_previous_participant_values_reproduce_existing_aggregation(self):
        from dare_wearables.visualization.hrv_legacy import filter_participant_hrv
        raw = pd.DataFrame(dict(day=np.repeat([1, 2, 3, 4], 4),
                                rmssd=[0., 10., 12., 500., 15., 18., 19., 20., 20., 21., 22., 23., 25., 26., 27., 28.],
                                mean_hr=np.arange(60., 76.), sdnn=np.arange(20., 36.), PIP=np.arange(16)/100+.2))
        filtered, _, _ = filter_participant_hrv(raw, subject="900001")
        # Frozen historical medians are independent of production nightly means.
        nightly = filtered.groupby("day")[list(report.METRICS)].median()
        components = self.components()
        for metric in report.METRICS:
            components[f"old_{metric}_filtered_median"] = components.day.map(filtered.groupby("day")[metric].median())
        actual = report.make_participant_comparison(components, ["900001"], "T0", "pipeline").iloc[0]
        for metric in report.METRICS:
            self.assertEqual(actual[f"old_{metric}"], nightly[metric].median())
            self.assertEqual(actual[f"old_{metric}_n_valid_nights"], nightly[metric].notna().sum())


if __name__ == "__main__":
    unittest.main()
