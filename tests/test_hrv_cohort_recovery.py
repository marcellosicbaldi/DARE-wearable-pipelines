"""Duplicate source times must never be resolved by selecting conflicting values."""
import importlib.util
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1]/"scripts/recover_hrv_cohort_nights.py"
spec = importlib.util.spec_from_file_location("hrv_cohort_recovery", SCRIPT)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


class CohortRecoveryTests(unittest.TestCase):
    def test_recovery_preserves_original_days_and_completed_outputs(self):
        batch = recovery.batch
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            source = root/"input"
            sensor = source/"900001/T0/Empatica"
            sleep = sensor/"sleep_circadian"
            sleep.mkdir(parents=True)
            indices = [pd.date_range(f"2024-01-0{day}", periods=420*64, freq=pd.Timedelta(seconds=1/64)) for day in (1, 2, 3)]
            index = indices[0].append(indices[1:])
            ppg = pd.DataFrame({"ppg": np.sin(np.arange(len(index))/64)}, index=index)
            acc = pd.DataFrame({"x": 0., "y": 0., "z": 1.}, index=index)
            # One identical pair and one conflicting pair occur only on day two.
            repeats = ppg.loc[[indices[1][64], indices[1][128]]].copy()
            repeats.iloc[1, 0] += 10.
            pd.concat([ppg, repeats]).sort_index().to_parquet(sensor/"ppg.parquet")
            pd.concat([acc, acc.loc[repeats.index]]).sort_index().to_parquet(sensor/"acc.parquet")
            pd.DataFrame([dict(night_id=day, guider_source="sleep_diary", spt_found=True,
                spt_start=idx[0], spt_end=idx[0]+pd.Timedelta(seconds=420)) for day, idx in enumerate(indices, 1)]).to_csv(sleep/"sleep_output_all_guiders.csv", index=False)
            config = batch.HRVConfig(input_root=source, output_root=root/"output", sleep_output_root=source,
                                     method="acc_sqa_5min", participant="900001")
            inventory = batch.freeze_inventory(config)
            before = {p: batch.digest(p) for p in sensor.rglob("*") if p.is_file()}
            stack.enter_context(patch.object(batch, "_MODEL", (object(), {}, {})))
            stack.enter_context(patch.object(batch, "init_worker"))
            stack.enter_context(patch.object(batch.pipeline, "detect_bursts", return_value=pd.DataFrame(columns=["start", "end"])))
            stack.enter_context(patch.object(batch.pipeline, "MSPTDfast", side_effect=lambda values, sampling_rate: ([], np.arange(32, len(values), 64))))
            stack.enter_context(patch.object(batch.pipeline, "signal_fixpeaks", return_value=(dict(ectopic=[], missed=[], extra=[], longshort=[]), None)))
            def quality(values, times, model, model_config, **kwargs):
                return (pd.DataFrame(dict(time_s=times, artifact_score=np.zeros(len(times)), quality_score=1., n_predictions=1, invalid_input=False)),
                        pd.DataFrame([dict(start_s=0., end_s=len(values)/64, status="synthetic")]))
            stack.enter_context(patch.object(batch.paper, "infer_quality", side_effect=quality))
            run, merged = root/"run", root/"final"
            original = batch.process_subject(inventory["subjects"][0], batch.asdict(config), str(run), {"test": 1})
            self.assertEqual(original["n_failed_nights"], 1)
            completed = {p: batch.digest(p) for p in (run/"night_runs/900001/night_001").rglob("*") if p.is_file()}
            batch.atomic_json(run/"run_manifest.json", {"complete": True, "inventory": inventory, "workflow": {"test": 1}})
            config_path = root/"config.toml"
            config_path.write_text(f'[heart_rate_variability]\ninput_root = "{source}"\noutput_root = "{root / "output"}"\nmethod = "acc_sqa_5min"\n')
            stack.enter_context(patch.object(sys, "argv", [str(SCRIPT), "--config", str(config_path), "--run-root", str(run),
                "--recovery-root", str(root/"recovery"), "--merged-root", str(merged), "--model-cache", str(root/"model")]))
            recovery.main()
            result = pd.read_csv(merged/"cohort_status.csv").iloc[0]
            self.assertEqual(result.n_completed_nights, 3)
            self.assertEqual(result.n_failed_nights, 0)
            nightly = pd.read_csv(Path(result.output_dir)/"hrv_nightly_summary.csv")
            self.assertEqual(nightly.day.tolist(), [1, 2, 3])
            self.assertEqual(nightly.recovered_source_duplicates.tolist(), [False, True, False])
            self.assertEqual(nightly.ppg_conflicting_rows_excluded.tolist(), [0, 2, 0])
            self.assertTrue(nightly.n_retained_windows.gt(0).all())
            self.assertTrue(all(batch.digest(p) == value for p, value in before.items()))
            self.assertTrue(all(batch.digest(p) == value for p, value in completed.items()))
            marker = json.loads((Path(result.output_dir)/"cohort_subject_completion.json").read_text())
            self.assertEqual(Path(marker["night_completion_paths"]["2"]).parents[3], (root/"recovery/900001/night_002").resolve())
            self.assertTrue(all(batch.digest(Path(result.output_dir)/name) == value for name, value in marker["outputs"].items()))
            first = json.loads((merged/"run_manifest.json").read_text())["recoveries"][0]
            recovery.main()  # Cached recovery retains the same timestamp audit.
            second = json.loads((merged/"run_manifest.json").read_text())["recoveries"][0]
            self.assertEqual(first["duplicate_timestamp_audit_sha256"], second["duplicate_timestamp_audit_sha256"])
            report_spec = importlib.util.spec_from_file_location("recovery_report", SCRIPT.with_name("report_hrv_cohort_differences.py"))
            report = importlib.util.module_from_spec(report_spec)
            report_spec.loader.exec_module(report)
            rows, _ = report.night_rows(inventory["subjects"][0], merged, "T0", "Empatica", "hrv")
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(row["new_outputs_verified"] for row in rows))

    def test_identical_rows_collapsed_conflicting_groups_entirely_excluded(self):
        index = pd.to_datetime([0, 1, 1, 2, 2, 3, 3, 4], unit="s", utc=True)
        frame = pd.DataFrame({"x": [0., 1., 1., 2., 2., 3., 3., 4.],
                              "y": [0., 1., 1., 2., 9., np.nan, np.nan, 4.]}, index=index)
        before = frame.copy(deep=True)
        clean, counts, audit = recovery.deduplicate_frame(frame)
        pd.testing.assert_frame_equal(before, frame)
        self.assertEqual(clean.index.tolist(), index[[0, 1, 5, 7]].tolist())
        self.assertEqual(counts, {"duplicate_timestamp_groups": 3, "conflicting_timestamp_groups": 1,
                                  "collapsed_identical_rows": 2, "conflicting_rows_excluded": 2,
                                  "total_duplicate_rows_removed": 4})
        self.assertEqual(audit.conflicting.tolist(), [False, True, False])
        self.assertTrue(clean.index.is_unique)
        self.assertTrue(clean.index.is_monotonic_increasing)
        self.assertTrue(pd.isna(clean.y.iloc[2]))

    def test_nan_and_finite_at_same_time_conflict(self):
        frame = pd.DataFrame({"ppg": [np.nan, 2.]}, index=pd.to_datetime([0, 0], unit="s", utc=True))
        clean, counts, audit = recovery.deduplicate_frame(frame)
        self.assertTrue(clean.empty)
        self.assertEqual(counts["conflicting_rows_excluded"], 2)
        self.assertEqual(counts["collapsed_identical_rows"], 0)
        self.assertTrue(audit.conflicting.all())

    def test_unique_samples_are_unchanged(self):
        frame = pd.DataFrame({"ppg": [1., 2., 3.]}, index=pd.date_range("2024-01-01", periods=3, freq="s", tz="UTC"))
        clean, counts, audit = recovery.deduplicate_frame(frame)
        pd.testing.assert_frame_equal(clean, frame)
        self.assertFalse(any(counts.values()))
        self.assertTrue(audit.empty)

    def test_cadence_quarantine_retains_only_native_runs_capable_of_full_windows(self):
        bad = np.arange(20)*8_000_000
        good = 1_000_000_000+np.arange(300*64)*15_625_000
        short = 400_000_000_000+np.arange(100*64)*15_625_000
        index = pd.to_datetime(np.r_[bad, good, short], unit="ns", utc=True)
        frame = pd.DataFrame({"ppg": np.arange(len(index))}, index=index)
        clean, counts, audit = recovery.quarantine_cadence(frame)
        pd.testing.assert_frame_equal(clean, frame.iloc[len(bad):len(bad)+len(good)])
        self.assertEqual(counts["cadence_rows_excluded"], len(bad)+len(short))
        self.assertEqual(counts["cadence_runs_retained"], 1)
        self.assertEqual(audit.retained.tolist(), [False, True, False])
        self.assertEqual(int(audit.n_samples.sum()), len(frame))

    def test_interleaved_native_grids_are_never_reconstructed_by_sample_selection(self):
        first = np.arange(300*64)*15_625_000
        interleaved = np.sort(np.r_[first, first+3_000_000])
        frame = pd.DataFrame({"ppg": 1.}, index=pd.to_datetime(interleaved, unit="ns", utc=True))
        clean, counts, audit = recovery.quarantine_cadence(frame)
        self.assertTrue(clean.empty)
        self.assertEqual(counts["cadence_rows_excluded"], len(frame))
        self.assertEqual(counts["cadence_runs_retained"], 0)
        self.assertEqual(audit.retained.tolist(), [False])


if __name__ == "__main__":
    unittest.main()
