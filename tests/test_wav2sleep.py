"""Synthetic diary, clock, continuity, and saved-result integrity regressions."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from dare_wearables.wrist.sleep_staging.diary import load_diary_windows
from dare_wearables.wrist.sleep_staging.ppg import load_ppg_window, prepare_ppg, validate_probabilities, PROBABILITY_COLUMNS
from dare_wearables.wrist.sleep_staging.pipeline import run_batch, run_lock, WorkerUnavailable
from dare_wearables.wrist.sleep_staging.wav2sleep_worker import padded_hours
from fallspredict_gp_pipeline.wrist.sleep_staging import Wav2SleepConfig, build_inventory


class FakeWorker:
    calls = 0
    fail = False

    def __init__(self, settings, log_path):
        self.report = {"synthetic": True}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def infer(self, input_path, output_path, n_epochs):
        type(self).calls += 1
        if self.fail:
            raise RuntimeError("Synthetic inference failure")
        frame = pd.read_parquet(input_path)
        assert frame.index[0] == 0
        probabilities = np.tile([0.1, 0.2, 0.3, 0.4], (n_epochs, 1))
        pd.DataFrame(probabilities, columns=PROBABILITY_COLUMNS).to_parquet(output_path, index=False)
        return {"n_epochs": n_epochs, "padded_hours": padded_hours(n_epochs)}


class Wav2SleepTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "input"
        self.input.mkdir()
        self.diary = self.root / "diary.csv"
        self.start = pd.Timestamp("2025-01-10T22:00:07", tz="Europe/Rome")
        self.end = self.start + pd.Timedelta(minutes=3, seconds=1)
        self.config = Wav2SleepConfig(self.input, self.diary, self.root / "results", self.root / "python",
                                      self.root / "model", sampling_hz=1.0, min_segment_minutes=0.5)
        FakeWorker.calls = 0
        FakeWorker.fail = False

    def write_diary(self, rows=None):
        rows = rows or [{"subject": "900001", "visit": "T0", "diary_start": self.start.isoformat(),
                         "diary_end": self.end.isoformat()}]
        pd.DataFrame(rows).to_csv(self.diary, index=False)

    def waveform(self, seconds=181, start=None, hz=1.0):
        start = self.start if start is None else start
        index = pd.date_range(start, periods=int(seconds*hz), freq=pd.Timedelta(seconds=1/hz))
        return pd.DataFrame({"PPG": np.sin(np.arange(len(index))*0.2)}, index=index)

    def write_ppg(self, folder="900001", frame=None):
        path = self.input / folder / "T0" / "Empatica" / "ppg.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = self.waveform() if frame is None else frame
        frame.rename(columns={"PPG": "ppg"}).to_parquet(path)
        return path

    def run_synthetic(self, **kwargs):
        return run_batch(build_inventory(self.config), self.config.to_dict(), worker_factory=FakeWorker,
                         progress=lambda _: None, **kwargs)

    def test_diary_keeps_incomplete_rows_and_flags_every_overlapping_window(self):
        self.write_diary([
            dict(subject="0900001", visit="T0", diary_start="2025-01-01 22:00", diary_end="2025-01-02 06:00"),
            dict(subject="900001", visit="T0", diary_start="2025-01-02 05:00", diary_end="2025-01-02 07:00"),
            dict(subject="900002", visit="T0", diary_start="", diary_end=""),
            dict(subject="900003", visit="T0", diary_start="2025-01-01 22:00", diary_end="2025-01-02 06:00"),
            dict(subject="900003", visit="T1", diary_start="2025-01-01 22:00", diary_end="2025-01-02 06:00"),
        ])
        rows = load_diary_windows(self.diary)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows.eligible.tolist(), [False, False, False, True])
        self.assertEqual(rows.subject.iloc[0], "900001")
        self.assertEqual(rows.reason.iloc[2], "missing_diary_boundary")

    def test_dst_is_elapsed_time_and_ambiguous_naive_boundary_is_rejected(self):
        self.write_diary([
            dict(subject="900001", visit="T0", diary_start="2025-10-25 22:00", diary_end="2025-10-26 07:00"),
            dict(subject="900002", visit="T0", diary_start="2025-10-26 02:30", diary_end="2025-10-26 07:00"),
        ])
        rows = load_diary_windows(self.diary)
        self.assertEqual(rows.duration_hours.iloc[0], 10)
        self.assertFalse(rows.eligible.iloc[1])

    def test_inventory_normalizes_folder_ids_and_excludes_missing_ppg(self):
        self.write_diary()
        self.write_ppg(folder="0900001")
        inventory = build_inventory(self.config)
        self.assertTrue(inventory.eligible.iloc[0])
        self.assertIn("0900001", inventory.ppg_path.iloc[0])
        Path(inventory.ppg_path.iloc[0]).unlink()
        self.assertEqual(build_inventory(self.config).reason.iloc[0], "missing_ppg_file")

    def test_aware_source_preserves_instants_and_naive_legacy_source_is_rejected(self):
        self.write_diary()
        source = self.waveform(start=self.start-pd.Timedelta(seconds=2), seconds=185)
        expected = source.iloc[2:183].copy()
        expected.index = expected.index.tz_convert("UTC")
        for naive in (False, True):
            with self.subTest(naive=naive):
                frame = source.copy()
                frame.index = frame.index.tz_localize(None) if naive else frame.index.tz_convert("UTC")
                path = self.write_ppg(frame=frame)
                if naive:
                    with self.assertRaisesRegex(ValueError, "Naive legacy PPG"):
                        load_ppg_window(path, self.start, self.end)
                else:
                    actual = load_ppg_window(path, self.start, self.end)
                    pd.testing.assert_frame_equal(actual, expected, check_freq=False)

    def test_exact_diary_grid_and_partial_tail_are_preserved(self):
        frame = self.waveform(start=self.start-pd.Timedelta(seconds=2), seconds=185)
        epochs, segments, _ = prepare_ppg(frame, self.start, self.end, sampling_hz=1, min_segment_minutes=0.5)
        self.assertEqual(len(epochs), 7)
        self.assertEqual(epochs.epoch_start.iloc[0], self.start.tz_convert("UTC"))
        self.assertEqual(epochs.epoch_end.iloc[-1], self.end.tz_convert("UTC"))
        self.assertEqual(epochs.status.iloc[-1], "partial_diary_epoch")
        self.assertEqual(segments[0].n_epochs, 6)
        self.assertEqual(segments[0].waveform.index[0], 0)

    def test_missing_and_nonfinite_samples_never_bridge_a_prediction_epoch(self):
        for finite in (False, True):
            frame = self.waveform(seconds=180)
            if finite:
                frame = frame.drop(frame.index[60])
            else:
                frame.iloc[60, 0] = np.nan
            epochs, segments, qc = prepare_ppg(frame, self.start, self.start+pd.Timedelta(seconds=180),
                                               sampling_hz=1, min_segment_minutes=0.5)
            self.assertEqual(epochs.status.iloc[2], "no_usable_ppg")
            self.assertEqual([(s.first_epoch, s.n_epochs) for s in segments], [(0, 2), (3, 3)])
            self.assertEqual(qc["usable_segments"], 2)

    def test_bad_cadence_duplicates_and_constant_signal(self):
        with self.assertRaisesRegex(ValueError, "cadence"):
            prepare_ppg(self.waveform(), self.start, self.end, sampling_hz=64)
        frame = self.waveform()
        with self.assertRaisesRegex(ValueError, "unique"):
            prepare_ppg(pd.concat([frame, frame.iloc[:1]]), self.start, self.end)
        frame.PPG = 1
        _, segments, qc = prepare_ppg(frame, self.start, self.end, sampling_hz=1, min_segment_minutes=0.5)
        self.assertEqual(segments, [])
        self.assertEqual(qc["constant_segments"], 1)

    def test_extended_length_is_never_truncated_to_ten_hours(self):
        self.assertEqual(padded_hours(1200), 10)
        self.assertEqual(padded_hours(1201), 11)
        self.assertEqual(padded_hours(2340), 20)

    def test_probabilities_require_finite_normalized_rows_and_exact_epoch_count(self):
        for array in (np.ones((2, 4)), np.full((2, 4), np.nan), np.full((3, 4), 0.25),
                      np.tile([-0.1, 0.2, 0.4, 0.5], (2, 1))):
            with self.assertRaises(ValueError):
                validate_probabilities(array, 2)

    def test_batch_saves_timestamps_audit_and_reuses_only_intact_outputs(self):
        self.write_diary()
        self.write_ppg()
        result = self.run_synthetic()
        predictions = result.load_predictions("0900001")
        self.assertEqual(predictions.status.eq("predicted").sum(), 6)
        self.assertEqual(predictions.predicted_stage.dropna().unique().tolist(), ["REM"])
        self.assertEqual(str(predictions.diary_start.dt.tz), "UTC")
        self.assertEqual(predictions.diary_start.iloc[0], self.start.tz_convert("UTC"))
        self.assertEqual(result.summary.predicted_sleep_minutes.iloc[0], 3)
        self.assertEqual(FakeWorker.calls, 1)
        self.run_synthetic(run_dir=result.run_dir)
        self.assertEqual(FakeWorker.calls, 1)
        path = next(result.run_dir.glob("subjects/*/*/*/predictions.parquet"))
        path.write_bytes(b"corrupt")
        self.assertTrue(result.load_predictions().empty)
        self.run_synthetic(run_dir=result.run_dir)
        self.assertEqual(FakeWorker.calls, 2)
        next(result.run_dir.glob("subjects/*/*/*/qc.json")).write_text("corrupt")
        self.run_synthetic(run_dir=result.run_dir)
        self.assertEqual(FakeWorker.calls, 3)

    def test_resume_rejects_changed_inputs_or_settings(self):
        self.write_diary()
        path = self.write_ppg()
        result = self.run_synthetic()
        changed = replace(self.config, min_segment_minutes=1)
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            run_batch(build_inventory(changed), changed.to_dict(), run_dir=result.run_dir,
                      worker_factory=FakeWorker, progress=lambda _: None)
        frame = pd.read_parquet(path)
        frame.ppg += 0.5
        frame.to_parquet(path)
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            self.run_synthetic(run_dir=result.run_dir)

    def test_failed_night_is_audited_and_retried(self):
        self.write_diary()
        self.write_ppg()
        FakeWorker.fail = True
        result = self.run_synthetic()
        self.assertEqual(result.summary.status.iloc[0], "error")
        self.assertTrue(result.load_predictions().empty)
        self.assertFalse(list(result.run_dir.glob("subjects/*/*/*/complete.json")))
        FakeWorker.fail = False
        recovered = self.run_synthetic(run_dir=result.run_dir)
        self.assertEqual(recovered.summary.status.iloc[0], "completed")

    def test_worker_transport_failure_stops_before_any_further_night(self):
        self.write_diary([
            dict(subject="900001", visit="T0", diary_start=self.start.isoformat(), diary_end=self.end.isoformat()),
            dict(subject="900002", visit="T0", diary_start=self.start.isoformat(), diary_end=self.end.isoformat()),
        ])
        self.write_ppg()
        self.write_ppg(folder="900002")
        class DeadWorker(FakeWorker):
            def infer(self, *args):
                raise WorkerUnavailable("Synthetic transport loss")
        result = run_batch(build_inventory(self.config), self.config.to_dict(), worker_factory=DeadWorker,
                           progress=lambda _: None)
        self.assertEqual(result.summary.status.tolist(), ["error", "not_run"])

    def test_saved_reader_rejects_changed_diary(self):
        self.write_diary()
        self.write_ppg()
        result = self.run_synthetic()
        with self.diary.open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "Diary changed"):
            result.load_predictions()

    def test_run_lock_and_configuration_are_explicit(self):
        with run_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "locked"):
                with run_lock(self.root):
                    pass
        with self.assertRaises(ValueError):
            replace(self.config, input_root=Path("relative"))
        with self.assertRaises(ValueError):
            replace(self.config, sensor="../escaped")
        with self.assertRaises(ValueError):
            replace(self.config, sampling_hz=float("nan"))
        example = Path(__file__).resolve().parents[1] / "configs/wav2sleep.example.toml"
        self.assertEqual(Wav2SleepConfig.from_toml(example).visits, ("T0",))


if __name__ == "__main__":
    unittest.main()
