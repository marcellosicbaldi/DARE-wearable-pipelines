"""Cohort checkpoints preserve source data and expose unresolved local times."""
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1]/"scripts/run_hrv_cohort_comparison.py"
spec = importlib.util.spec_from_file_location("hrv_cohort_run", SCRIPT)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class CohortRunTests(unittest.TestCase):
    def test_unresolved_clock_fold_samples_are_excluded_without_guessing(self):
        index = pd.DatetimeIndex(["2024-10-27 01:59:59", "2024-10-27 02:00:00",
                                  "2024-10-27 02:59:59", "2024-10-27 03:00:00"])
        frame = pd.DataFrame({"ppg": [1., 2., 3., 4.]}, index=index)
        start = pd.Timestamp("2024-10-27 01:00", tz="Europe/Rome")
        end = pd.Timestamp("2024-10-27 04:00", tz="Europe/Rome")
        result, qc = batch.bounded_frame(frame, start, end, "Europe/Rome")
        self.assertEqual(result.ppg.tolist(), [1., 4.])
        self.assertEqual(qc["n_unresolved_local_samples"], 2)
        self.assertEqual(frame.ppg.tolist(), [1., 2., 3., 4.])

    def test_night_checkpoint_resume_consolidation_and_source_identity(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            source = root/"input"
            sensor = source/"900001/T0/Empatica"
            sleep = sensor/"sleep_circadian"
            sleep.mkdir(parents=True)
            index = pd.date_range("2024-01-01", periods=420*64, freq=pd.Timedelta(seconds=1/64))
            pd.DataFrame({"ppg": np.sin(np.arange(len(index))/64)}, index=index).to_parquet(sensor/"ppg.parquet")
            pd.DataFrame({"x": 0., "y": 0., "z": 1.}, index=index).to_parquet(sensor/"acc.parquet")
            pd.DataFrame([dict(night_id=1, guider_source="sleep_diary", spt_found=True,
                spt_start=index[0], spt_end=index[0]+pd.Timedelta(seconds=420))]).to_csv(sleep/"sleep_output_all_guiders.csv", index=False)
            config = batch.HRVConfig(input_root=source, output_root=root/"output", sleep_output_root=source,
                                     method="acc_sqa_5min", participant="900001")
            inventory = batch.freeze_inventory(config)
            self.assertEqual(inventory["n_nights"], 1)
            original = {p: batch.digest(p) for p in sensor.rglob("*") if p.is_file()}
            stack.enter_context(patch.object(batch, "_MODEL", (object(), {}, {})))
            stack.enter_context(patch.object(batch.pipeline, "detect_bursts", return_value=pd.DataFrame(columns=["start", "end"])))
            detector = stack.enter_context(patch.object(batch.pipeline, "MSPTDfast", side_effect=lambda values, sampling_rate: ([], np.arange(32, len(values), 64))))
            stack.enter_context(patch.object(batch.pipeline, "signal_fixpeaks", return_value=(dict(ectopic=[], missed=[], extra=[], longshort=[]), None)))
            def quality(values, times, model, config, **kwargs):
                return (pd.DataFrame(dict(time_s=times, artifact_score=np.zeros(len(times)), quality_score=1., n_predictions=1, invalid_input=False)),
                        pd.DataFrame([dict(start_s=0., end_s=len(values)/64, status="synthetic")]))
            stack.enter_context(patch.object(batch.paper, "infer_quality", side_effect=quality))
            run = root/"run"
            result = batch.process_subject(inventory["subjects"][0], batch.asdict(config), str(run), {"test": 1})
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["n_completed_nights"], 1)
            self.assertEqual(result["n_failed_nights"], 0)
            self.assertEqual(result["n_retained_windows"], 3)
            self.assertEqual(detector.call_count, 1)
            target = Path(result["output_dir"])
            self.assertEqual(pd.read_csv(target/"hrv_nightly_summary.csv").n_retained_windows.iloc[0], 3)
            self.assertTrue(pd.isna(pd.read_csv(target/"hrv_participant_summary.csv").hrv_rmssd_nightly_mean_median.iloc[0]))
            again = batch.process_subject(inventory["subjects"][0], batch.asdict(config), str(run), {"test": 1})
            self.assertEqual(again["n_retained_windows"], 3)
            self.assertEqual(detector.call_count, 1)
            self.assertTrue(all(batch.digest(p) == h for p, h in original.items()))


if __name__ == "__main__":
    unittest.main()
