"""Production defaults, absence of value trimming, and source isolation."""
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dare_wearables.aggregation import hrv
from dare_wearables.wrist.heart_rate_variability.config import HRVConfig, DEFAULT_METHOD


class ProductionHRVTests(unittest.TestCase):
    def windows(self):
        frame = pd.DataFrame({"subject": ["900001"] * 5, "day": [1, 1, 1, 2, 3],
                             "rmssd": [0., 10., 500., 10., 20.], "sdnn": [0., 20., 1000., 20., 40.],
                             "mean_hr": [60.] * 5, "PIP": [0.] * 5, "window_length_s": [300.] * 5,
                             "retained": [True] * 5, "quality_pass": [True] * 5, "metrics_valid": [True] * 5})
        frame["spt_start"] = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(frame.day - 1, unit="D")
        frame["spt_end"] = frame.spt_start + pd.Timedelta(hours=1)
        frame["window_start"] = frame.spt_start + pd.to_timedelta(frame.groupby("day").cumcount(), unit="min")
        frame["window_end"] = frame.window_start + pd.Timedelta(minutes=5)
        frame["interpolated_fraction"] = [0., .1, .2, .3, .4]
        return frame

    def test_nightly_means_preserve_zero_and_extremes_before_participant_median(self):
        raw = self.windows()
        before = raw.copy(deep=True)
        out = hrv.aggregate_hrv_windows(raw).iloc[0]
        # Means are [170, 10, 20], so the participant median is 20 (not 10).
        self.assertEqual(out.hrv_rmssd, 20.)
        self.assertEqual(out.hrv_sdnn, 40.)
        self.assertEqual(out.hrv_PIP, 0.)
        self.assertEqual(out.hrv_PIP_n_valid_nights, 3)
        self.assertEqual(out.hrv_n_windows, 5)
        pd.testing.assert_frame_equal(raw, before)
        # Unequal numbers of windows must not give nights unequal participant weights.
        raw.loc[3:, "rmssd"] = 0.
        self.assertEqual(hrv.aggregate_hrv_windows(raw).hrv_rmssd.iloc[0], 0.)

    def test_one_window_per_night_is_enough_but_participant_requires_three_nights(self):
        raw = self.windows().iloc[[0, 3, 4]].copy()
        raw.loc[raw.day.eq(3), "rmssd"] = np.nan
        out = hrv.aggregate_hrv_windows(raw).iloc[0]
        self.assertEqual(out.hrv_n_valid_nights, 3)
        self.assertEqual(out.hrv_rmssd_n_valid_nights, 2)
        self.assertTrue(pd.isna(out.hrv_rmssd))
        self.assertEqual(out.hrv_PIP, 0.)

    def test_rejected_candidates_cannot_enter_aggregation(self):
        raw = self.windows()
        raw.loc[raw.day.eq(1), "retained"] = False
        out = hrv.aggregate_hrv_windows(raw).iloc[0]
        self.assertEqual(out.hrv_n_windows, 2)
        self.assertEqual(out.hrv_n_valid_nights, 2)
        self.assertTrue(pd.isna(out.hrv_rmssd))

    def test_loader_refuses_legacy_and_keeps_subjects_with_no_accepted_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"900001/T0/Empatica/hrv"
            folder.mkdir(parents=True)
            path = folder/"hrv_night.csv"
            self.windows().drop(columns=["retained"]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "expected production ACC\\+SQA"):
                hrv.aggregate_hrv(root)
            self.windows().iloc[:0].to_csv(path, index=False)
            out = hrv.aggregate_hrv(root).iloc[0]
            self.assertEqual(out.subject, "900001")
            self.assertEqual(out.hrv_n_windows, 0)
            self.assertTrue(pd.isna(out.hrv_rmssd))
            raw = self.windows()
            raw.loc[0, "quality_pass"] = False
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "quality_pass"):
                hrv.aggregate_hrv(root)
            raw.loc[0, "quality_pass"] = True
            raw.loc[0, "window_length_s"] = 60
            raw.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "exact five-minute"):
                hrv.aggregate_hrv(root)

    def test_all_public_entry_points_default_to_acc_sqa(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"hrv.local.toml"
            path.write_text('[heart_rate_variability]\ninput_root="/synthetic/input"\noutput_root="/synthetic/output"\nparticipant="900001"\n')
            configs = [HRVConfig(Path("/synthetic/input"), Path("/synthetic/output")),
                       HRVConfig.from_paths(input_root="/synthetic/input", output_root="/synthetic/output"),
                       HRVConfig.from_toml(path)]
            self.assertTrue(all(c.method == DEFAULT_METHOD for c in configs))
            for package in ("dare_wearables", "fallspredict_gp_pipeline", "fallspredict_pipeline"):
                module = importlib.import_module(package+".wrist.heart_rate_variability.pipeline")
                with patch("dare_wearables.wrist.heart_rate_variability.paper.run_acc_sqa_pipeline", return_value={"new": True}) as run:
                    result = module.run_hrv_pipeline(input_root="/synthetic/input", output_root="/synthetic/output", participant="900001")
                    self.assertEqual(result, {"new": True})
                    self.assertEqual(run.call_args.args[0].method, DEFAULT_METHOD)

    def test_overall_aggregation_routes_the_separate_hrv_root(self):
        from fallspredict_gp_pipeline.aggregation import overall
        empty = pd.DataFrame()
        with patch.object(overall, "aggregate_hrv", return_value=empty) as run, \
             patch.object(overall, "aggregate_heart_rate", return_value=(empty, empty)), \
             patch.object(overall, "aggregate_gait", return_value=(empty, empty)), \
             patch.object(overall, "aggregate_activity_intensity", return_value=empty):
            overall._build_non_sleep_domain_frames("sensor-root", visit="T0", recruitment_tracker_path=None,
                                                   hrv_silver_root="new-hrv-root")
            run.assert_called_once_with("new-hrv-root", visit="T0")


if __name__ == "__main__":
    unittest.main()
