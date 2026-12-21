"""Sleep coverage must be assessed before nightly counts and aggregation."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from dare_wearables.aggregation.minimum_data import apply_minimum_observations
from dare_wearables.aggregation.sleep import SLEEP_WEAR_POLICY, assess_sleep_wear, assess_subject_sleep_wear
from fallspredict_gp_pipeline.aggregation.sleep import aggregate_sleep, write_sleep_exports


class SleepWearCoverageTests(unittest.TestCase):
    def assess(self, *, nonwear=(), start="2024-01-01 22:00", end="2024-01-02 06:00",
               spt_start=None, spt_end=None, recording_start="2024-01-01", recording_end="2024-01-03",
               **kwargs):
        sleep = pd.DataFrame({"guider_start": [start], "guider_end": [end],
                              "spt_start": [spt_start or start], "spt_end": [spt_end or end]})
        nw = pd.DataFrame(nonwear, columns=["start", "end"])
        return assess_sleep_wear(sleep, nw, recording_start=recording_start,
                                 recording_end=recording_end, **kwargs).iloc[0]

    def test_exact_85_percent_passes_and_slightly_less_fails(self):
        # 72 minutes is exactly 15% of eight hours.
        exact = self.assess(nonwear=[("2024-01-01 22:00", "2024-01-01 23:12")])
        below = self.assess(nonwear=[("2024-01-01 22:00", "2024-01-01 23:12:01")])
        self.assertEqual(exact.guider_wear_fraction, .85)
        self.assertTrue(exact.sleep_wear_valid)
        self.assertFalse(below.sleep_wear_valid)
        self.assertEqual(below.sleep_wear_exclusion_reason, "insufficient_wear")

    def test_overlapping_nonwear_is_unioned_and_clipped_to_window(self):
        row = self.assess(nonwear=[
            ("2024-01-01 21:00", "2024-01-01 22:30"),
            ("2024-01-01 22:15", "2024-01-01 23:00"),
            ("2024-01-02 06:00", "2024-01-02 08:00"),
        ])
        self.assertEqual(row.guider_nonwear_minutes, 60)
        self.assertEqual(row.guider_wear_fraction, .875)
        self.assertTrue(row.sleep_wear_valid)

    def test_short_surviving_spt_cannot_hide_missing_guider_coverage(self):
        inputs = dict(nonwear=[("2024-01-01 22:10", "2024-01-02 06:00")],
                      spt_start="2024-01-01 22:00", spt_end="2024-01-01 22:10")
        guider = self.assess(**inputs)
        spt = self.assess(**inputs, wear_window="spt")
        self.assertEqual(guider.spt_wear_fraction, 1)
        self.assertFalse(guider.sleep_wear_valid)
        self.assertTrue(spt.sleep_wear_valid)

    def test_unobserved_recording_edges_are_not_assumed_worn_or_double_counted(self):
        row = self.assess(recording_start="2024-01-02 00:00",
                          nonwear=[("2024-01-01 22:00", "2024-01-02 01:00")])
        self.assertEqual(row.guider_unobserved_minutes, 120)
        self.assertEqual(row.guider_nonwear_minutes, 60)
        self.assertEqual(row.guider_wear_fraction, 5 / 8)
        self.assertFalse(row.sleep_wear_valid)

    def test_empty_nonwear_table_is_distinct_from_missing_or_malformed_evidence(self):
        self.assertTrue(self.assess().sleep_wear_valid)
        with self.assertRaisesRegex(ValueError, "invalid nonwear interval"):
            self.assess(nonwear=[("2024-01-02", "2024-01-01")])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            pd.DataFrame({"guider_source": ["HDCZA"], "spt_found": [True]}).to_csv(
                path / "sleep_output_all_guiders.csv", index=False,
            )
            with self.assertRaisesRegex(FileNotFoundError, "sleep_nonwear_windows"):
                assess_subject_sleep_wear(path)
            pd.DataFrame(columns=["start", "end"]).to_csv(path / "sleep_nonwear_windows.csv", index=False)
            with self.assertRaisesRegex(FileNotFoundError, "recording_info"):
                assess_subject_sleep_wear(path)

    def test_invalid_bounds_and_thresholds_cannot_pass(self):
        row = self.assess(start="bad", spt_start="2024-01-01 22:00")
        self.assertFalse(row.sleep_wear_valid)
        self.assertEqual(row.sleep_wear_exclusion_reason, "invalid_window_bounds")
        for fraction in (-.1, 1.1, np.nan, np.inf):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                self.assess(min_wear_fraction=fraction)
        with self.assertRaisesRegex(ValueError, "wear_window"):
            self.assess(wear_window="other")

    def assess_utc(self, *, unknown=(), **kwargs):
        return self.assess(
            start="2024-01-01 22:00Z", end="2024-01-02 06:00Z",
            recording_start="2024-01-01 00:00Z", recording_end="2024-01-03 00:00Z",
            unknown_df=pd.DataFrame(unknown, columns=["start", "end"]), **kwargs,
        )

    def test_internal_unknown_time_is_not_wear_even_outside_the_surviving_spt(self):
        row = self.assess_utc(
            unknown=[("2024-01-02 02:00Z", "2024-01-02 06:00Z")],
            spt_start="2024-01-01 22:00Z", spt_end="2024-01-02 02:00Z",
        )
        self.assertEqual(row.guider_internal_unknown_minutes, 240)
        self.assertEqual(row.guider_unobserved_minutes, 240)
        self.assertEqual(row.guider_observed_minutes, 240)
        self.assertEqual(row.guider_nonwear_minutes, 0)
        self.assertEqual(row.guider_wear_fraction, .5)
        self.assertEqual(row.spt_wear_fraction, 1)
        self.assertFalse(row.sleep_wear_valid)
        self.assertEqual(row.sleep_wear_policy, SLEEP_WEAR_POLICY)

    def test_unknown_nonwear_overlap_has_one_owner_and_no_double_subtraction(self):
        row = self.assess_utc(
            unknown=[("2024-01-01 21:00Z", "2024-01-01 22:30Z"),
                     ("2024-01-01 22:15Z", "2024-01-01 23:00Z")],
            nonwear=[("2024-01-01 22:30Z", "2024-01-01 23:30Z")],
        )
        self.assertEqual(row.guider_unobserved_minutes, 60)
        self.assertEqual(row.guider_nonwear_minutes, 30)
        self.assertEqual(row.guider_wear_minutes, 390)
        self.assertEqual(row.guider_wear_fraction, 390 / 480)
        self.assertEqual(row.guider_wear_minutes + row.guider_nonwear_minutes
                         + row.guider_unobserved_minutes, 480)

    def test_edges_and_internal_unknown_intervals_are_clipped_before_union(self):
        row = self.assess(
            start="2024-01-01 22:00Z", end="2024-01-02 06:00Z",
            recording_start="2024-01-02 00:00Z", recording_end="2024-01-02 05:00Z",
            unknown_df=pd.DataFrame({"start": ["2024-01-01 23:00Z"], "end": ["2024-01-02 01:00Z"]}),
            nonwear=[("2024-01-02 00:30Z", "2024-01-02 01:30Z")],
        )
        self.assertEqual(row.guider_recording_edge_unobserved_minutes, 180)
        self.assertEqual(row.guider_internal_unknown_minutes, 60)
        self.assertEqual(row.guider_unobserved_minutes, 240)
        self.assertEqual(row.guider_nonwear_minutes, 30)
        self.assertEqual(row.guider_wear_minutes, 210)

    def test_unknown_85_percent_boundary_preserves_nanosecond_precision(self):
        end = pd.Timestamp("2024-01-01 23:12Z")
        for extra, expected in [(pd.Timedelta(0), True), (pd.Timedelta(1, "ns"), False)]:
            with self.subTest(extra=extra):
                row = self.assess_utc(unknown=[(pd.Timestamp("2024-01-01 22:00Z"), end + extra)])
                self.assertEqual(bool(row.sleep_wear_valid), expected)

    def test_dst_elapsed_windows_and_both_autumn_occurrences_remain_distinct(self):
        for start, end, hours, unknown, missing in [
            ("2025-03-30 00:00+01:00", "2025-03-31 00:00+02:00", 23,
             [("2025-03-30 01:30+01:00", "2025-03-30 03:30+02:00")], 60),
            ("2025-10-26 00:00+02:00", "2025-10-27 00:00+01:00", 25,
             [("2025-10-26 02:10+02:00", "2025-10-26 02:20+02:00"),
              ("2025-10-26 02:10+01:00", "2025-10-26 02:20+01:00")], 20),
        ]:
            with self.subTest(start=start):
                row = self.assess(start=start, end=end, recording_start=start, recording_end=end,
                                  unknown_df=pd.DataFrame(unknown, columns=["start", "end"]))
                self.assertEqual(row.guider_unobserved_minutes, missing)
                self.assertEqual(row.guider_observed_minutes, hours * 60 - missing)
                self.assertAlmostEqual(row.guider_wear_fraction, 1 - missing / (hours * 60))

    def test_aware_coverage_requires_explicit_audit_and_rejects_mixed_clocks(self):
        with self.assertRaisesRegex(ValueError, "unknown-time evidence"):
            self.assess(start="2024-01-01 22:00Z", end="2024-01-02 06:00Z",
                        recording_start="2024-01-01 00:00Z", recording_end="2024-01-03 00:00Z")
        with self.assertRaisesRegex(ValueError, "naive and aware"):
            self.assess_utc(unknown=[("2024-01-01 22:00", "2024-01-01 23:00")])
        with self.assertRaisesRegex(ValueError, "invalid unknown-time"):
            self.assess_utc(unknown=[("2024-01-02 01:00Z", "2024-01-01 23:00Z")])
        self.assertTrue(self.assess_utc().sleep_wear_valid)
        self.assertEqual(self.assess().sleep_wear_policy, "sleep-wear-legacy-span-v1")

    def test_saved_utc_recordings_require_unknown_time_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = self.write_recording(Path(temp))
            for name, columns in [("sleep_output_all_guiders.csv", ["guider_start", "guider_end", "spt_start", "spt_end"]),
                                  ("sleep_nonwear_windows.csv", ["start", "end"]),
                                  ("recording_info.csv", ["start_time", "end_time"])]:
                frame = pd.read_csv(folder / name)
                for column in columns:
                    frame[column] = pd.to_datetime(frame[column]).dt.tz_localize("UTC")
                if name == "recording_info.csv":
                    frame["time_policy"] = "utc-acquisition-v1"
                frame.to_csv(folder / name, index=False)
            with self.assertRaisesRegex(FileNotFoundError, "sleep_unknown_time"):
                assess_subject_sleep_wear(folder)
            pd.DataFrame(columns=["start", "end"]).to_csv(folder / "sleep_unknown_time.csv", index=False)
            rows = assess_subject_sleep_wear(folder)
            self.assertTrue(rows.sleep_wear_policy.eq(SLEEP_WEAR_POLICY).all())
            self.assertEqual(int(rows.sleep_wear_valid.sum()), 5)

    def write_recording(self, root):
        folder = root / "900001/T0/Empatica/sleep_circadian"
        folder.mkdir(parents=True)
        nights, nonwear = [], []
        for guider, days in [("sleep_diary", [1, 2, 3, 4]), ("HDCZA", [6, 7, 8])]:
            for i, day in enumerate(days):
                start = pd.Timestamp(f"2024-01-{day:02} 22:00")
                end = start + pd.Timedelta(hours=8)
                nights.append({"guider_source": guider, "night_id": i + 1, "spt_found": True,
                               "guider_start": start, "guider_end": end, "spt_start": start, "spt_end": end,
                               "TST": str(pd.Timedelta(hours=i + 1))})
                if day == days[-1]:
                    nonwear.append({"start": start, "end": start + pd.Timedelta(minutes=80)})
        pd.DataFrame(nights).to_csv(folder / "sleep_output_all_guiders.csv", index=False)
        pd.DataFrame(nonwear).to_csv(folder / "sleep_nonwear_windows.csv", index=False)
        pd.DataFrame({"start_time": ["2024-01-01"], "end_time": ["2024-01-10"],
                      "accel_freq_hz": [64]}).to_csv(folder / "recording_info.csv", index=False)
        pd.DataFrame({"IS": [.5]}).to_csv(folder / "circadian_metrics.csv", index=False)
        return folder

    def test_mean_median_counts_and_final_minimum_use_only_qualifying_nights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_recording(root)
            for method in ("mean", "median"):
                with self.subTest(method=method):
                    summary = aggregate_sleep(root, method=method)
                    row = summary.iloc[0]
                    self.assertEqual(row.sleep_diary_n_valid_nights, 3)
                    self.assertEqual(row.sleep_diary_tst_min, 120)
                    self.assertEqual(row.hdcza_n_valid_nights, 2)
                    self.assertEqual(row.hdcza_tst_min, 90)
                    self.assertEqual(row.circadian_IS, .5)
                    masked = apply_minimum_observations(summary).iloc[0]
                    self.assertTrue(pd.isna(masked.hdcza_tst_min))
                    self.assertEqual(masked.sleep_diary_tst_min, 120)
                    self.assertEqual(masked.hdcza_n_valid_nights, 2)
            output = root / "exports"
            write_sleep_exports(root, output_dir=output)
            audit = pd.read_csv(output / "sleep_T0_wear_qc.csv")
            self.assertEqual(len(audit), 7)
            self.assertEqual((~audit.sleep_wear_valid).sum(), 2)
            self.assertTrue({"guider_wear_fraction", "spt_wear_fraction"}.issubset(audit))

    def test_ravenna_policy_is_not_changed_by_the_empatica_default(self):
        from fallspredict_pipeline.aggregation.sleep import aggregate_sleep as aggregate_ravenna
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "900001/T0/GENEActiv/sleep_circadian"
            folder.mkdir(parents=True)
            pd.DataFrame({"guider_source": ["HDCZA"], "spt_found": [True],
                          "TST": ["0 days 06:00:00"]}).to_csv(folder / "sleep_output_all_guiders.csv", index=False)
            self.assertEqual(aggregate_ravenna(root).iloc[0].hdcza_n_valid_nights, 1)


if __name__ == "__main__":
    unittest.main()
