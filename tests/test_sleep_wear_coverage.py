"""Sleep coverage must be assessed before nightly counts and aggregation."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from dare_wearables.aggregation.minimum_data import apply_minimum_observations
from dare_wearables.aggregation.sleep import assess_sleep_wear, assess_subject_sleep_wear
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
