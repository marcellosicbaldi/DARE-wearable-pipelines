"""Federated recovery retains historical stage identities and immutable outputs."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import test_empatica_dependents as fixtures

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/refresh_empatica_recovery.py"
sys.path.insert(0, str(SCRIPT.parent))
try:
    spec = importlib.util.spec_from_file_location("empatica_recovery_refresh", SCRIPT)
    recovery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recovery)
finally:
    sys.path.pop(0)


class RecoveryRefreshTests(unittest.TestCase):
    def fixture(self, root):
        runner = fixtures.runner
        config, inputs, parent = fixtures.fixture(root)

        def partial(stage, row, description):
            if stage == "sleep" and row["participant"] == "900002":
                raise ValueError("Synthetic null-axis failure")
            return fixtures.saved_core_stage(stage, row, description)

        with patch.object(runner, "_record_stage", side_effect=partial):
            status = runner.run(config)
        self.assertEqual(int(status.status.eq("failed").sum()), 3)
        repair_config, other_inputs, repaired = fixtures.fixture(root / "recovery")
        for path in repair_config.parent.glob("*.toml"):
            text = path.read_text().replace(str(other_inputs), str(inputs))
            text = text.replace('["900001", "900002"]', '["900002"]')
            path.write_text(text)
        with patch.object(runner, "_record_stage", side_effect=fixtures.saved_core_stage):
            status = runner.run(repair_config, stages=["sleep", "hrv"])
        self.assertFalse(status.status.eq("failed").any())
        return parent, repaired, root / "combined"

    def test_refresh_uses_repaired_sleep_and_hrv_only_without_resigning_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, repaired, output = self.fixture(Path(tmp))
            before = {str(path): recovery.runner._digest(path)
                      for root in (parent, repaired) for path in root.rglob("*") if path.is_file()}
            plan = recovery.refresh(parent, repaired, output)
            self.assertEqual(plan["status"], "planned")
            self.assertFalse(output.exists())
            with patch.object(recovery.runner, "run", side_effect=AssertionError("No processing allowed")):
                result = recovery.refresh(parent, repaired, output, write=True)
            self.assertEqual(result["status"], "completed")
            self.assertEqual({name: recovery.runner._digest(name) for name in before}, before)
            table = pd.read_csv(output / "aggregation/T0/sleep_T0_median.csv", dtype={"subject": str})
            self.assertEqual(table.subject.tolist(), ["900001", "900002"])
            provenance = json.loads((output / "empatica_aggregation_refresh.json").read_text())
            self.assertFalse(provenance["inference_executed"])
            self.assertTrue(provenance["source_stage_signatures_retained"])
            for record in provenance["stage_providers"]:
                expected = repaired if record["participant"] == "900002" and record["stage"] != "heart-rate" else parent
                self.assertEqual(Path(record["source_root"]), expected.resolve())
            for name, digest in provenance["outputs"].items():
                self.assertEqual(recovery.runner._digest(output / name), digest)
            for name, target in provenance["saved_result_links"].items():
                self.assertEqual((output / name).resolve(), Path(target))
            metadata = (output / "aggregation/T0/hrv_T0_aggregation.json").read_text()
            self.assertNotIn(".staging-", metadata)
            self.assertIn(str(output.resolve()), metadata)
            with self.assertRaises(FileExistsError):
                recovery.refresh(parent, repaired, output, write=True)

    def test_mismatched_recovery_protocol_or_configuration_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, repaired, output = self.fixture(Path(tmp))
            path = repaired / "empatica_dependents_manifest.json"
            manifest = json.loads(path.read_text())
            config = Path(manifest["configurations"]["sleep"])
            config.write_text(config.read_text() + 'min_valid_days = 99\n')
            with self.assertRaisesRegex(ValueError, "analysis settings"):
                recovery.refresh(parent, repaired, output)
            self.assertFalse(output.exists())
        with tempfile.TemporaryDirectory() as tmp:
            parent, repaired, output = self.fixture(Path(tmp))
            path = repaired / "empatica_dependents_manifest.json"
            manifest = json.loads(path.read_text()); manifest["recordings"][0]["acc"] += 1
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "inventory or protocol window"):
                recovery.refresh(parent, repaired, output)

    def test_changing_source_aborts_publication_and_keeps_source_links_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, repaired, output = self.fixture(Path(tmp))
            path = parent / "wrist/900001/T0/Empatica/sleep_circadian/sleep_unknown_time.csv"
            aggregate = recovery.runner._aggregate

            def mutate(description):
                result = aggregate(description)
                path.write_text(path.read_text() + "\n")
                return result

            with patch.object(recovery.runner, "_aggregate", side_effect=mutate):
                with self.assertRaisesRegex(ValueError, "evidence changed"):
                    recovery.refresh(parent, repaired, output, write=True)
            self.assertTrue(path.is_file())
            self.assertFalse(output.exists())
            self.assertFalse(list(Path(tmp).glob(".combined.staging-*")))
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                recovery.refresh(parent, repaired, output)


if __name__ == "__main__":
    unittest.main()
