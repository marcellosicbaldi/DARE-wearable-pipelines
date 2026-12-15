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


if __name__ == "__main__":
    unittest.main()
