"""Scientific invariants and isolated-output integration; synthetic signals only."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dare_wearables.wrist.heart_rate_variability import pipeline as legacy
from dare_wearables.wrist.heart_rate_variability.config import HRVConfig
from dare_wearables.wrist.heart_rate_variability import paper


class AccSqaTests(unittest.TestCase):
    def test_small_clock_reanchors_split_sqa_support_without_changing_samples(self):
        from dare_wearables.common.recording import continuous_intersections
        start = pd.Timestamp("2024-01-01", tz="UTC")
        ns = start.value + np.arange(20*64, dtype=np.int64)*15625000
        ns[10*64:] += 100000  # 0.1-ms re-anchor, inside the legacy 2% cadence tolerance.
        index = pd.DatetimeIndex(ns, tz="UTC")
        ppg = pd.DataFrame({"ppg": np.arange(len(index))}, index=index)
        acc = pd.DataFrame({"x": 0., "y": 0., "z": 1.}, index=index)
        old = continuous_intersections(acc, ppg, acc_frequency=64, ppg_frequency=64, split_irregular=True)
        new = continuous_intersections(acc, ppg, acc_frequency=64, ppg_frequency=64, split_irregular=True,
                                       cadence_rtol=paper.FROZEN["cadence_rtol"],
                                       cadence_atol_seconds=paper.FROZEN["cadence_atol_seconds"])
        self.assertEqual(len(old), 1)
        self.assertEqual(len(new), 2)
        pd.testing.assert_frame_equal(pd.concat([p for _, p in new]), ppg)

    def test_grid_has_no_short_fallback_or_off_grid_tail(self):
        anchor = pd.Timestamp("2024-01-01", tz="Europe/Rome")
        windows = list(paper.fixed_windows(anchor + pd.Timedelta(seconds=10), anchor + pd.Timedelta(seconds=620), anchor))
        self.assertEqual([k for k, _, _ in windows], [1, 2, 3, 4, 5])
        self.assertTrue(all((b-a).total_seconds() == 300 for _, a, b in windows))
        self.assertEqual(list(paper.fixed_windows(anchor, anchor + pd.Timedelta(seconds=299), anchor)), [])

    def test_ten_percent_counts_time_including_brief_flags_and_unknown(self):
        start = pd.Timestamp("2024-01-01", tz="UTC")
        index = pd.date_range(start, periods=300*64, freq=pd.Timedelta(seconds=1/64))
        samples = pd.DataFrame({"artifact_score": np.zeros(len(index))}, index=index)
        # Thirty separate one-second episodes count, despite being brief.
        for second in range(0, 300, 10):
            samples.iloc[second*64:(second+1)*64, 0] = .5
        end = start + pd.Timedelta(seconds=300)
        stats = paper.window_quality(samples, start, end, 64)
        self.assertEqual(stats["artifact_seconds"], 30)
        self.assertTrue(stats["quality_pass"])
        samples.iloc[-1, 0] = .5
        self.assertFalse(paper.window_quality(samples, start, end, 64)["quality_pass"])
        samples.iloc[-1, 0] = np.nan
        stats = paper.window_quality(samples, start, end, 64)
        self.assertFalse(stats["has_complete_quality"])
        self.assertEqual(stats["unscored_seconds"], 1/64)
        self.assertFalse(paper.window_quality(samples.iloc[1:], start, end, 64)["quality_pass"])

    def test_formulas_match_legacy_and_hr_is_mean_of_instantaneous_rates(self):
        values = np.tile([.8, 1., 1.2], 100)
        metrics = paper.interval_metrics(values)
        self.assertAlmostEqual(metrics["rmssd"], np.sqrt(np.mean(np.diff(values*1000)**2)))
        self.assertAlmostEqual(metrics["sdnn"], np.std(values*1000, ddof=1))
        self.assertEqual(metrics["PIP"], legacy.compute_HRF(values*1000))
        self.assertAlmostEqual(metrics["mean_hr"], np.mean(60/values))
        self.assertNotAlmostEqual(metrics["mean_hr"], 60/values.mean())
        self.assertTrue(all(np.isnan(v) for v in paper.interval_metrics(np.r_[values, np.nan]).values()))

    def test_padded_movement_bursts_are_unioned(self):
        start = pd.Timestamp("2024-01-01", tz="UTC")
        bursts = pd.DataFrame({"start": [start, start+pd.Timedelta(seconds=2.5)],
                               "end": [start+pd.Timedelta(seconds=2), start+pd.Timedelta(seconds=5)]})
        used = paper._union_bursts(bursts, start, start+pd.Timedelta(minutes=10))
        self.assertEqual(len(used), 1)
        self.assertEqual(used.end.iloc[0], start+pd.Timedelta(seconds=6))

    def test_summary_counts_union_time_and_requires_three_nights(self):
        start = pd.Timestamp("2024-01-01", tz="UTC")
        nights = pd.DataFrame([{"spt_start": start+pd.Timedelta(days=d), "spt_end": start+pd.Timedelta(days=d, minutes=10),
                               "source_night_id": d+1, "sleep_window_source": "synthetic"} for d in range(3)])
        windows = []
        for day in range(1, 4):
            for offset, rmssd in [(0, 0.), (60, 30.)]:
                left = start+pd.Timedelta(days=day-1, seconds=offset)
                windows.append(dict(day=day, retained=True, window_start=left, window_end=left+pd.Timedelta(minutes=5),
                                    rmssd=rmssd, sdnn=40., PIP=.5, mean_hr=60.))
        windows = pd.DataFrame(windows)
        nightly, subjects = paper.summarize_windows(windows, nights, "900001", "T0")
        self.assertEqual(nightly.retained_seconds.tolist(), [360.]*3)
        self.assertEqual(nightly.rmssd_mean.tolist(), [15.]*3)
        self.assertEqual(subjects.hrv_rmssd_n_valid_nights.iloc[0], 3)
        self.assertEqual(subjects.hrv_rmssd_nightly_mean_median.iloc[0], 15.)
        windows.loc[windows.day.eq(3), "retained"] = False
        _, subjects = paper.summarize_windows(windows, nights, "900001", "T0")
        self.assertTrue(pd.isna(subjects.hrv_rmssd_nightly_mean_median.iloc[0]))

    def fixture(self, root):
        source = root / "silver"
        destination = root / "silver_hrv_acc_sqa"
        sensor = source / "900001/T0/Empatica"
        sensor.mkdir(parents=True)
        # A timestamp gap at 360--420 seconds separates detector/model contexts.
        index = pd.date_range("2024-01-01", periods=780*64, freq=pd.Timedelta(seconds=1/64), tz="Europe/Rome")
        keep = np.r_[np.ones(360*64, bool), np.zeros(60*64, bool), np.ones(360*64, bool)]
        index = index[keep]
        t = np.arange(len(index))/64
        pd.DataFrame({"ppg": np.sin(2*np.pi*t)}, index=index).to_parquet(sensor/"ppg.parquet")
        pd.DataFrame({"x": 0., "y": 0., "z": 1.}, index=index).to_parquet(sensor/"acc.parquet")
        sleep = sensor / "sleep_circadian"
        sleep.mkdir()
        pd.DataFrame([dict(night_id=1, guider_source="sleep_diary", spt_found=True,
                           spt_start=index[0], spt_end=index[0]+pd.Timedelta(seconds=780))]).to_csv(sleep/"sleep_output_all_guiders.csv", index=False)
        config = HRVConfig(input_root=source, output_root=destination, sleep_output_root=source,
                           participant="900001", method=paper.METHOD)
        return config, source

    @staticmethod
    def quality(values, times, model, config, **kwargs):
        # A 31-second poor run rejects the first window but not the second.
        scores = np.where(times < 31., .75, .1)
        frame = pd.DataFrame(dict(time_s=times, artifact_score=scores, quality_score=1-scores,
                                  n_predictions=1, invalid_input=False))
        return frame, pd.DataFrame([dict(start_s=0., end_s=len(values)/64, status="synthetic")])

    def test_end_to_end_selection_gaps_cache_and_input_preservation(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            config, source = self.fixture(Path(tmp))
            original = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
            stack.enter_context(patch.object(paper, "load_sqa", return_value=(object(), {}, {"synthetic": True})))
            infer = stack.enter_context(patch.object(paper, "infer_quality", side_effect=self.quality))
            stack.enter_context(patch.object(legacy, "detect_bursts", return_value=pd.DataFrame(columns=["start", "end"])))
            detector = stack.enter_context(patch.object(legacy, "MSPTDfast", side_effect=lambda values, sampling_rate: ([], np.arange(32, len(values), 64))))
            flags = dict(ectopic=[5], missed=[], extra=[], longshort=[])
            stack.enter_context(patch.object(legacy, "signal_fixpeaks", return_value=(flags, None)))
            result = legacy.run_hrv_pipeline_from_config(config)
            self.assertEqual(result["status"], "completed")
            candidates = pd.read_csv(result["output_dir"]/"hrv_windows_all.csv")
            accepted = pd.read_csv(result["hrv_output_path"])
            self.assertEqual(len(candidates), 4)
            self.assertEqual(len(accepted), 2)
            self.assertTrue(candidates.window_length_s.eq(300).all())
            self.assertTrue(accepted.mean_hr.eq(60).all())
            self.assertTrue(candidates.loc[~candidates.retained, "rejection_reason"].eq("poor_ppg_over_10pct").all())
            self.assertEqual(infer.call_count, 2)
            ibi = pd.read_parquet(result["ibi_output_path"])
            self.assertEqual(ibi.quiet_segment_id.nunique(), 2)
            self.assertEqual(ibi.interpolated.sum(), 2)
            for _, group in ibi.groupby("quiet_segment_id"):
                self.assertTrue(np.array_equal(group.right_beat_id.to_numpy()[:-1], group.left_beat_id.to_numpy()[1:]))
                self.assertTrue(group.ibi.eq(1.).all())
            self.assertEqual(legacy.run_hrv_pipeline_from_config(config)["reason"], "HRV already computed")
            self.assertEqual(detector.call_count, 2)
            (result["output_dir"]/"sqa_samples.parquet").write_bytes(b"invalidated")
            legacy.run_hrv_pipeline_from_config(config)
            self.assertEqual(detector.call_count, 4)
            self.assertTrue(all(p.read_bytes() == payload for p, payload in original.items()))
            self.assertFalse((source/"900001/T0/Empatica/hrv").exists())

    def test_rejects_shared_output_root_before_mutating_inputs(self):
        config = HRVConfig(input_root=Path("/synthetic/silver"), output_root=Path("/synthetic/silver"), method=paper.METHOD)
        with self.assertRaisesRegex(ValueError, "separate"):
            legacy.run_hrv_pipeline_from_config(config, participant="900001")

    def test_empty_results_are_auditable_and_failures_clear_partial_outputs(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            config, _ = self.fixture(Path(tmp))
            stack.enter_context(patch.object(paper, "load_sqa", return_value=(object(), {}, {})))
            stack.enter_context(patch.object(paper, "infer_quality", side_effect=self.quality))
            stack.enter_context(patch.object(legacy, "detect_bursts", return_value=pd.DataFrame(columns=["start", "end"])))
            detector = stack.enter_context(patch.object(legacy, "MSPTDfast", return_value=([], [])))
            result = legacy.run_hrv_pipeline_from_config(config)
            self.assertTrue(pd.read_csv(result["hrv_output_path"]).empty)
            rejected = pd.read_csv(result["output_dir"]/"hrv_windows_all.csv")
            self.assertEqual(len(rejected), 4)
            self.assertTrue(rejected.rejection_reason.str.contains("insufficient_or_invalid_intervals").all())
            self.assertTrue(pd.read_csv(result["nightly_summary_path"]).n_retained_windows.eq(0).all())
            self.assertEqual(legacy.run_hrv_pipeline_from_config(config)["reason"], "HRV already computed")
            config.skip_existing = False
            detector.side_effect = RuntimeError("synthetic failure")
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                legacy.run_hrv_pipeline_from_config(config)
            self.assertFalse(result["hrv_output_path"].exists())
            self.assertFalse((result["output_dir"]/"hrv_completion.json").exists())

    def test_profile_loads_from_example_and_unknown_method_is_rejected(self):
        root = Path(__file__).resolve().parents[1]
        config = HRVConfig.from_toml(root/"configs/hrv_acc_sqa.example.toml")
        self.assertEqual(config.method, paper.METHOD)
        self.assertNotEqual(config.input_root, config.output_root)
        api_config = HRVConfig.from_paths(input_root="/synthetic/silver", output_root="/synthetic/silver_hrv_acc_sqa", method=paper.METHOD)
        self.assertEqual(api_config.sleep_output_root, api_config.input_root)
        config.method = "misspelled"
        with self.assertRaisesRegex(ValueError, "Unknown HRV method"):
            legacy.run_hrv_pipeline_from_config(config)


if __name__ == "__main__":
    unittest.main()
