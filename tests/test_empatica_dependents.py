"""Selection, output preservation and dependency checks without model inference."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/reprocess_empatica_dependents.py"
spec = importlib.util.spec_from_file_location("dependents", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture(root, *, naive=False):
    source, output = root / "inputs", root / "new_analyses"
    for participant in ("900001", "900002", "900003"):
        folder = source / participant / "T0/Empatica"
        folder.mkdir(parents=True)
        for stream in ("acc", "ppg", "temp"):
            pd.DataFrame({"value": [1., 2.]}, index=pd.date_range("2025-01-01", periods=2,
                        freq="s", tz=None if naive else "UTC")).to_parquet(folder / f"{stream}.parquet")
        (folder / "empatica_conversion.json").write_text(json.dumps({"status": "completed", "time_policy": runner.TIME_POLICY}))
    def config(name, section, extra):
        path = root / name
        path.write_text(f'[{section}]\ninput_root = {json.dumps(str(source))}\noutput_root = {json.dumps(str(output))}\n'+extra)
        return path
    sleep = config("sleep.toml", "empatica_sleep", 'sleep_wake_algorithm = "vh2015"\n')
    sleep.write_text(sleep.read_text().replace("input_root", "silver_root"))
    sleep.write_text(sleep.read_text().replace(str(output),str(output/'wrist')))
    hr = config("hr.toml", "heart_rate", 'visits = ["T0"]\n')
    hr.write_text(hr.read_text().replace(str(output),str(output/'wrist')))
    hrv = config("hrv.toml", "heart_rate_variability", f'sleep_output_root = {json.dumps(str(output/"wrist"))}\n')
    hrv.write_text(hrv.read_text().replace(f'output_root = {json.dumps(str(output))}',f'output_root = {json.dumps(str(output/"hrv"))}'))
    path = config("run.toml", "empatica_dependents", 'participant_ids = ["900001", "900002"]\n')
    with path.open("a") as handle:
        for key, value in (("sleep_config", sleep), ("heart_rate_config", hr), ("hrv_config", hrv)):
            handle.write(f'{key} = {json.dumps(str(value))}\n')
    return path, source, output


def saved_core_stage(stage, row, description):
    """Saved UTC outputs with three covered nights and one internal-gap night."""
    if stage != "sleep":
        return {"status": "skipped", "reason": "Synthetic recording has no cardiac predictions"}
    folder = Path(description["wrist_output_root"]) / row["participant"] / "T0/Empatica/sleep_circadian"
    folder.mkdir(parents=True)
    nights = []
    for day in range(1, 5):
        start = pd.Timestamp(f"2025-01-{day:02} 22:00Z")
        end = start + pd.Timedelta(hours=8)
        nights.append({"night_id": day, "guider_source": "sleep_diary", "spt_found": True,
                       "guider_start": start, "guider_end": end, "spt_start": start, "spt_end": end,
                       "TST": "0 days 06:00:00", "WASO": "0 days 02:00:00"})
    pd.DataFrame(nights).to_csv(folder / "sleep_output_all_guiders.csv", index=False)
    pd.DataFrame(columns=["start", "end"]).to_csv(folder / "sleep_nonwear_windows.csv", index=False)
    pd.DataFrame({"start": ["2025-01-04 23:00Z"], "end": ["2025-01-05 00:20Z"]}).to_csv(
        folder / "sleep_unknown_time.csv", index=False)
    pd.DataFrame({"start_time": ["2025-01-01 00:00Z"], "end_time": ["2025-01-06 00:00Z"],
                  "accel_freq_hz": [64.], "time_policy": [runner.TIME_POLICY]}).to_csv(
        folder / "recording_info.csv", index=False)
    pd.DataFrame({"IS": [.5]}).to_csv(folder / "circadian_metrics.csv", index=False)
    pd.DataFrame({"n_days": [3], "dur_day_window_min_mean": [900.]}).to_csv(
        folder / "activity_intensity_summary.csv", index=False)
    return {"status": "completed"}


class DependentsTests(unittest.TestCase):
    def test_plan_is_read_only_and_does_not_expand_to_other_subjects(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, source, output = fixture(Path(tmp))
            result = runner.plan(config)
            self.assertEqual([r["participant"] for r in result["recordings"]], ["900001", "900002"])
            self.assertFalse(output.exists())
            config.write_text(config.read_text().replace('["900001", "900002"]', '[]'))
            with self.assertRaisesRegex(ValueError, "explicit"):
                runner.plan(config)

    def test_naive_inputs_and_unowned_old_outputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, output = fixture(Path(tmp), naive=True)
            with self.assertRaisesRegex(ValueError, "aware UTC"):
                runner.plan(config)
        with tempfile.TemporaryDirectory() as tmp:
            config, _, output = fixture(Path(tmp))
            output.mkdir();sentinel=output/"old_result.txt";sentinel.write_text("keep")
            with self.assertRaises(FileExistsError):
                runner.run(config, ["sleep"])
            self.assertEqual(sentinel.read_text(), "keep")

    def test_failures_block_hrv_and_aggregation_without_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, output = fixture(Path(tmp))
            with patch.object(runner, "_record_stage") as stage:
                result = runner.run(config, ["hrv", "aggregate"])
                stage.assert_not_called()
            self.assertTrue(result.status.eq("failed").all())
            self.assertTrue((output/"_rerun_logs").is_dir())

    def test_pilot_reuse_and_changed_dependency_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, output = fixture(Path(tmp))
            def execute(stage, row, description):
                folder=output/'wrist'/row["participant"]/"T0/Empatica/sleep_circadian"
                folder.mkdir(parents=True,exist_ok=True)
                (folder/"sleep_output.csv").write_text("new UTC output")
                return {"status":"completed"}
            with patch.object(runner, "_record_stage", side_effect=execute) as stage:
                runner.run(config, ["sleep"], participants=["900001"])
                self.assertEqual(stage.call_count,1)
                result=runner.run(config, ["sleep"], participants=["900001"])
                self.assertEqual(stage.call_count,1)
                self.assertEqual(result.status.tolist(),["reused_verified_outputs"])
                # Give HRV a valid completion depending on the current sleep
                # marker; editing sleep later must invalidate its cached result.
                row=runner.plan(config)["recordings"][0]
                sleep_marker=runner._marker(output,row,"sleep")
                runner._write(runner._marker(output,row,"hrv"),dict(
                    signature=runner.plan(config)["signature"],outputs={},
                    dependencies={str(sleep_marker):runner._digest(sleep_marker)}))
            (output/"wrist/900001/T0/Empatica/sleep_circadian/sleep_output.csv").write_text("changed manually")
            with patch.object(runner,"_record_stage") as stage:
                result=runner.run(config,["hrv"],participants=["900001"])
                stage.assert_not_called()
            self.assertEqual(result.status.tolist(),["failed"])

    def test_changed_source_identity_cannot_reuse_analysis_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, source, _ = fixture(Path(tmp))
            runner._prepare(runner.plan(config))
            report=source/"900001/T0/Empatica/empatica_conversion.json"
            value=json.loads(report.read_text());value["additional_audit"]=True
            report.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,"changed"):
                runner._prepare(runner.plan(config))

    def completed_fixture(self, root):
        config, source, output = fixture(root)
        with patch.object(runner, "_record_stage", side_effect=saved_core_stage):
            result = runner.run(config)
        self.assertFalse(result.status.eq("failed").any(), result.to_string())
        return config, source, output

    def test_domain_exports_find_sensor_folder_and_hash_completed_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, output = self.completed_fixture(Path(tmp))
            export = output / "aggregation/T0"
            sleep = pd.read_csv(export / "sleep_T0_median.csv", dtype={"subject": str})
            activity = pd.read_csv(export / "activity_intensity_T0.csv", dtype={"subject": str})
            self.assertEqual(sleep.subject.tolist(), ["900001", "900002"])
            self.assertEqual(activity.subject.tolist(), ["900001", "900002"])
            self.assertEqual(sleep.sleep_diary_n_valid_nights.tolist(), [3, 3])
            self.assertEqual(sleep.sleep_diary_tst_min.tolist(), [360., 360.])
            qc = pd.read_csv(export / "sleep_T0_wear_qc.csv")
            self.assertEqual(int((~qc.sleep_wear_valid).sum()), 2)
            self.assertEqual(qc.loc[~qc.sleep_wear_valid, "guider_internal_unknown_minutes"].tolist(), [80., 80.])
            scope = json.loads((export / "selection_scope.json").read_text())
            self.assertEqual(scope["aggregation_policy"], runner.AGGREGATION_POLICY)
            description = runner.plan(config)
            marker = runner._marker(output, {"participant": "selection", "visit": "T0"}, "aggregate")
            self.assertTrue(runner._valid_completion(marker, description["signature"]))
            self.assertIn(str((export / "sleep_T0_median.csv").resolve()), json.loads(marker.read_text())["outputs"])
            (export / "sleep_T0_median.csv").write_text("corrupted export")
            self.assertFalse(runner._valid_completion(marker, description["signature"]))

    def test_refresh_is_read_only_until_requested_and_preserves_source_signatures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, source = self.completed_fixture(root)
            destination = root / "refreshed"
            hashes = {str(p): runner._digest(p) for p in source.rglob("*") if p.is_file()}
            planned = runner.refresh_aggregation(source, destination)
            self.assertEqual(planned["status"], "planned")
            self.assertFalse(destination.exists())
            self.assertEqual(planned["verified_recording_stages"], 6)
            with patch.object(runner, "_record_stage", side_effect=AssertionError("No processing allowed")):
                result = runner.refresh_aggregation(source, destination, write=True)
            self.assertEqual(result["status"], "completed")
            self.assertEqual({name: runner._digest(name) for name in hashes}, hashes)
            provenance = json.loads((destination / "empatica_aggregation_refresh.json").read_text())
            self.assertEqual(provenance["source_signature"], planned["source_signature"])
            self.assertTrue(provenance["source_stage_signatures_retained"])
            self.assertFalse(provenance["inference_executed"])
            self.assertEqual(len(pd.read_csv(destination / "aggregation/T0/sleep_T0_median.csv")), 2)
            for name, digest in provenance["outputs"].items():
                self.assertEqual(runner._digest(destination / name), digest)
            with self.assertRaises(FileExistsError):
                runner.refresh_aggregation(source, destination, write=True)
            with self.assertRaisesRegex(ValueError, "overlap"):
                runner.refresh_aggregation(source, source / "nested", write=True)

    def test_refresh_rejects_modified_source_and_aborts_atomic_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, source = self.completed_fixture(root)
            destination = root / "refreshed"
            file = source / "wrist/900001/T0/Empatica/sleep_circadian/sleep_unknown_time.csv"
            original_aggregate = runner._aggregate

            def change_source(description):
                result = original_aggregate(description)
                file.write_text(file.read_text() + "\n")
                return result

            with patch.object(runner, "_aggregate", side_effect=change_source):
                with self.assertRaisesRegex(ValueError, "Source evidence changed"):
                    runner.refresh_aggregation(source, destination, write=True)
            self.assertFalse(destination.exists())
            self.assertFalse(list(root.glob(".refreshed.staging-*")))
            with self.assertRaisesRegex(ValueError, "unverified sleep"):
                runner.refresh_aggregation(source, destination, write=True)


if __name__ == "__main__":
    unittest.main()
