"""Cardio support: elapsed time, filtering, independent periods, and final QC retention."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dare_wearables.aggregation import heart_rate as hr, hrv
from dare_wearables.aggregation.cardio_support import union_seconds, HRV_SUPPORT_COLUMNS
from dare_wearables.aggregation.minimum_data import apply_minimum_observations


def fixture_times(*args, **kwargs):
    value = pd.to_datetime(*args, **kwargs)
    if isinstance(value, pd.DatetimeIndex) and value.tz is None:
        return value.tz_localize("Europe/Rome")
    if isinstance(value, pd.Series) and value.dt.tz is None:
        return value.dt.tz_localize("Europe/Rome")
    return value


def fixture_timestamp(*args, **kwargs):
    value = pd.Timestamp(*args, **kwargs)
    return value.tz_localize("Europe/Rome") if value.tz is None else value


def fixture_range(*args, **kwargs):
    value = pd.date_range(*args, **kwargs)
    return value.tz_localize("Europe/Rome") if value.tz is None else value


class CardioSupportTests(unittest.TestCase):
    def hrv_windows(self):
        frame = pd.DataFrame(dict(subject=["900001"] * 5, day=[1, 1, 1, 2, 3],
            rmssd=[0., 10., 500., 10., 20.], sdnn=[0., 20., 1000., 20., 40.],
            mean_hr=[60.] * 5, PIP=[0.] * 5, retained=[True] * 5,
            quality_pass=[True] * 5, metrics_valid=[True] * 5, window_length_s=[300.] * 5,
            interpolated_fraction=[0., .1, .2, .3, .4]))
        frame["spt_start"] = fixture_timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(frame.day - 1, unit="D")
        frame["spt_end"] = frame.spt_start + pd.Timedelta(hours=1)
        frame["window_start"] = frame.spt_start + pd.to_timedelta([0, 1, 2, 0, 0], unit="min")
        frame["window_end"] = frame.window_start + pd.Timedelta(minutes=5)
        return frame

    def summary(self, values, start, end, **overrides):
        policy = dict(min_usable_minutes=30., min_coverage_fraction=.5, sample_interval_seconds=2.)
        return hr._hr_period_summary(values, start, end, **(policy | overrides))

    def test_hr_exact_boundaries_gaps_duplicates_and_clipping(self):
        start = fixture_timestamp("2024-01-01")
        end = start + pd.Timedelta(hours=1)
        centers = fixture_range(start + pd.Timedelta(seconds=1), periods=900, freq="2s")
        values = pd.Series(60., index=centers)
        at_boundary = self.summary(values, start, end)
        self.assertEqual(at_boundary["usable_minutes"], 30.)
        self.assertEqual(at_boundary["coverage_fraction"], .5)
        self.assertEqual(at_boundary["median_hr"], 60.)
        doubled = pd.concat([values, values]).sort_index()
        self.assertEqual(self.summary(doubled, start, end)["usable_minutes"], 30.)
        below = self.summary(values.iloc[:-1], start, end)
        self.assertTrue(np.isnan(below["median_hr"]))
        self.assertIn("insufficient_minutes", below["support_status"])
        self.assertIn("insufficient_coverage", below["support_status"])
        # A long gap is never filled or inferred to be a slower sampling rate.
        sparse = pd.Series(60., index=pd.DatetimeIndex([start, end - pd.Timedelta(seconds=1)]))
        self.assertEqual(self.summary(sparse, start, end)["usable_minutes"], 3 / 60)
        # Enough minutes can still fail the full-period coverage fraction.
        low_fraction = self.summary(values, start, start + pd.Timedelta(hours=2))
        self.assertEqual(low_fraction["support_status"], "insufficient_coverage")
        # A shorter, completely observed period can fail the absolute minimum.
        too_short = self.summary(values.iloc[:600], start, start + pd.Timedelta(minutes=20))
        self.assertEqual(too_short["support_status"], "insufficient_minutes")

    def test_hr_coverage_uses_only_finite_positive_post_filter_estimates(self):
        start = fixture_timestamp("2024-01-01")
        values = pd.Series([60.] * 900 + [1000., 0., -1., np.nan, np.inf, -np.inf],
                           index=fixture_range(start + pd.Timedelta(seconds=1), periods=906, freq="2s"))
        summary = self.summary(values, start, start + pd.Timedelta(hours=1))
        self.assertEqual(summary["n_usable_estimates"], 900)
        self.assertEqual(summary["usable_minutes"], 30.)
        self.assertEqual(summary["median_hr"], 60.)

    def test_hr_dip_requires_each_side_and_counts_follow_support(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sensor = root / "7/T0/Empatica"
            (sensor / "beliefppg").mkdir(parents=True)
            (sensor / "hrv").mkdir()
            sleeps = pd.DataFrame({"night_id": range(1, 5),
                "spt_start": fixture_range("2024-01-01 22:00", periods=4, freq="D"),
                "spt_end": fixture_range("2024-01-02 06:00", periods=4, freq="D")})
            sleeps.to_csv(sensor / "hrv/hrv_sleep_windows_selected.csv", index=False)
            index = fixture_range("2024-01-01 22:00:01", "2024-01-05 05:59:59", freq="2s")
            values = pd.Series(80., index=index, name="hr")
            for row in sleeps.itertuples():
                values.loc[(index >= row.spt_start) & (index < row.spt_end)] = 60.
            # Night 2 has only 30 minutes: its preceding daytime remains usable.
            values.loc[(index >= fixture_timestamp("2024-01-02 22:30")) &
                       (index < fixture_timestamp("2024-01-03 06:00"))] = np.nan
            # Day before night 3 is absent; the nighttime remains usable.
            values.loc[(index >= fixture_timestamp("2024-01-03 06:00")) &
                       (index < fixture_timestamp("2024-01-03 22:00"))] = np.nan
            values.to_frame().to_csv(sensor / "beliefppg/hr_belief.csv")
            subjects, audit = hr.aggregate_heart_rate(root, recruitment_tracker_path=None, time_shift_seconds=0)
        row = subjects.iloc[0]
        self.assertEqual(row.hr_n_valid_nights, 3)
        self.assertEqual(row.hr_n_valid_days, 2)
        self.assertEqual(row.hr_dip_n_valid_pairs, 1)
        self.assertEqual(row.hr_n_rejected_nights, 1)
        self.assertEqual(row.hr_n_rejected_days, 1)
        self.assertEqual(row.median_hr_night, 60.)
        self.assertTrue(np.isnan(row.median_hr_day))
        self.assertTrue(np.isnan(row.hr_dip_pct))
        self.assertEqual(row.hr_day_usable_minutes_min, 960.)
        self.assertEqual(row.hr_day_coverage_fraction_min, 1.)
        self.assertEqual(audit.loc[1, "hr_night_support_status"], "insufficient_coverage")
        self.assertEqual(audit.loc[1, "median_hr_day"], 80.)
        self.assertTrue(np.isnan(audit.loc[1, "hr_dip_pct"]))
        self.assertEqual(audit.loc[2, "median_hr_night"], 60.)
        pd.testing.assert_frame_equal(subjects, apply_minimum_observations(subjects))

    def test_hr_duplicate_rows_do_not_weight_the_median(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hr.csv"
            pd.DataFrame({"hr": [60., 100., 100.]},
                         index=fixture_times(["2024-01-01", "2024-01-01", "2024-01-01 00:00:02"],
                                              format="mixed")).to_csv(path)
            result = hr._read_hr_file(path, time_shift_seconds=0)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.hr.tolist(), [100.])
        self.assertEqual(result.attrs["timestamp_quality"]["conflicting_rows_excluded"], 2)

    def test_hrv_support_unions_overlap_and_retains_qc_below_three_nights(self):
        windows = self.hrv_windows().iloc[:4].copy()
        result = hrv.aggregate_hrv_windows(windows)
        row = result.iloc[0]
        self.assertTrue(np.isnan(row.hrv_rmssd))
        self.assertEqual(row.hrv_retained_minutes_total, 12.)
        self.assertEqual(row.hrv_retained_minutes_per_night_min, 5.)
        self.assertEqual(row.hrv_retained_minutes_per_night_median, 6.)
        self.assertEqual(row.hrv_coverage_fraction_per_night_min, 5 / 60)
        self.assertEqual(row.hrv_n_windows_per_night_min, 1)
        self.assertAlmostEqual(row.hrv_interpolated_fraction_nightly_median, .2)
        self.assertEqual(row.hrv_interpolated_fraction_window_max, .3)
        self.assertTrue(result[list(HRV_SUPPORT_COLUMNS)].notna().all().all())
        pd.testing.assert_frame_equal(result, apply_minimum_observations(result))
        # Rejected windows cannot inflate coverage or interpolation summaries.
        windows.loc[windows.day.eq(1), "retained"] = False
        row = hrv.aggregate_hrv_windows(windows).iloc[0]
        self.assertEqual(row.hrv_retained_minutes_total, 5.)

    def test_hrv_loader_requires_saved_support_and_rejects_bad_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "900001/T0/Empatica/hrv"
            target.mkdir(parents=True)
            raw = self.hrv_windows()
            path = target / "hrv_night.csv"
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "missing saved HRV support"):
                hrv.aggregate_hrv(root)
            raw.groupby("day")[["spt_start", "spt_end"]].first().reset_index().to_csv(
                target / "hrv_nightly_summary.csv", index=False)
            result = hrv.aggregate_hrv(root)
            self.assertEqual(result.hrv_retained_minutes_total.iloc[0], 17.)
            raw.loc[0, "rmssd"] = np.nan
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "nonfinite physiological"):
                hrv.aggregate_hrv(root)
            raw.loc[0, "rmssd"] = 0.
            raw.loc[0, "interpolated_fraction"] = 1.1
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Invalid HRV interpolation"):
                hrv.aggregate_hrv(root)
            raw.loc[0, "interpolated_fraction"] = 0.
            raw.loc[0, "window_start"] = raw.loc[0, "spt_start"] - pd.Timedelta(minutes=1)
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "inside SPT"):
                hrv.aggregate_hrv(root)

    def test_union_uses_physical_elapsed_time_across_dst(self):
        start = fixture_timestamp("2024-10-27 01:30", tz="Europe/Rome")
        end = fixture_timestamp("2024-10-27 03:30", tz="Europe/Rome")
        self.assertEqual(union_seconds([start, start], [end, end]), 3 * 3600)
        with self.assertRaises(ValueError):
            union_seconds([pd.NaT], [end])

    def test_final_cohort_masks_keep_support_and_do_not_fill_other_cohort(self):
        from dare_wearables.aggregation.cohorts import combine_cohort_frames
        from dare_wearables.aggregation.analysis_exclusions import apply_analysis_exclusions, AnalysisExclusions
        bo = hrv.aggregate_hrv_windows(self.hrv_windows().iloc[:4]).assign(group="BO")
        ra = pd.DataFrame(dict(group=["RA"], subject=["900002"], visit=["T0"]))
        combined, _, _ = combine_cohort_frames({"BO": bo, "RA": ra})
        final = apply_analysis_exclusions(combined, exclusions=AnalysisExclusions()).set_index("group")
        self.assertEqual(final.loc["BO", "hrv_retained_minutes_total"], 12.)
        self.assertTrue(np.isnan(final.loc["BO", "hrv_rmssd"]))
        self.assertTrue(final.loc["RA", list(HRV_SUPPORT_COLUMNS)].isna().all())

    def test_overall_writes_audits_and_routes_hr_policy(self):
        from fallspredict_gp_pipeline.aggregation import overall
        empty = pd.DataFrame()
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(overall, "aggregate_hrv_with_support", return_value=(empty, empty)), \
             patch.object(overall, "aggregate_heart_rate", return_value=(empty, empty)) as run, \
             patch.object(overall, "aggregate_gait", return_value=(empty, empty)), \
             patch.object(overall, "aggregate_activity_intensity", return_value=empty):
            overall._build_non_sleep_domain_frames("sensor", visit="T0", recruitment_tracker_path=None,
                hr_min_usable_minutes=40., hr_min_coverage_fraction=.6, audit_dir=Path(folder))
            self.assertEqual(run.call_args.kwargs["min_usable_minutes"], 40.)
            self.assertEqual(run.call_args.kwargs["min_coverage_fraction"], .6)
            self.assertTrue((Path(folder) / "beliefppg_hr_T0_support_nightly.csv").is_file())
            self.assertTrue((Path(folder) / "hrv_T0_support_nightly.csv").is_file())

    def test_gait_metadata_does_not_merge_clinical_columns_into_sensor_export(self):
        from fallspredict_gp_pipeline.aggregation import overall
        empty = pd.DataFrame()
        with patch.object(overall, "aggregate_redcap") as clinical, \
             patch.object(overall, "aggregate_sleep", return_value=empty), \
             patch.object(overall, "aggregate_hrv", return_value=empty), \
             patch.object(overall, "aggregate_heart_rate", return_value=(empty, empty)), \
             patch.object(overall, "aggregate_gait", return_value=(empty, empty)) as gait, \
             patch.object(overall, "aggregate_activity_intensity", return_value=empty):
            overall.aggregate_all("sensor", gait_redcap_csv="metadata.csv")
            clinical.assert_not_called()
            gait.assert_called_once_with("sensor", visit="T0", redcap_csv="metadata.csv")


if __name__ == "__main__":
    unittest.main()
