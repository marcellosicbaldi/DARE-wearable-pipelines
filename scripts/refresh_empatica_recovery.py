#!/usr/bin/env python3
"""Combine verified saved stages and a targeted sleep/HRV recovery into new exports."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import reprocess_empatica_dependents as runner


def refresh(parent_root, recovery_root, output_root, *, write=False):
    parent_root, recovery_root, output_root = map(runner._path, (parent_root, recovery_root, output_root))
    if output_root.exists():
        raise FileExistsError("Choose a new summary destination; existing results are immutable.")
    manifests, expected = {}, {}

    def expect(path, digest=None):
        path = str(Path(path).resolve())
        digest = runner._digest(path) if digest is None else digest
        if path in expected and expected[path] != digest:
            raise ValueError("Inconsistent recorded hashes: " + path)
        expected[path] = digest

    for root in (parent_root, recovery_root):
        path = root / "empatica_dependents_manifest.json"
        blob = path.read_bytes()
        manifest = json.loads(blob)
        expect(path, hashlib.sha256(blob).hexdigest())
        if manifest.get("time_policy") != runner.TIME_POLICY or Path(manifest["output_root"]).resolve() != root:
            raise ValueError("Sources must be owned UTC dependent-analysis runs.")
        for key, subdir in [("wrist_output_root", "wrist"), ("hrv_output_root", "hrv")]:
            if Path(manifest[key]).resolve() != root / subdir:
                raise ValueError("Saved stage roots must belong to their source run.")
        manifests[root] = manifest
    parent, recovery = manifests[parent_root], manifests[recovery_root]
    if parent_root == recovery_root or parent["input_root"] != recovery["input_root"]:
        raise ValueError("Parent and recovery must be separate runs of the same acquisition inputs.")
    for root in (parent_root, recovery_root, Path(parent["input_root"]).resolve()):
        if root == output_root or root in output_root.parents or output_root in root.parents:
            raise ValueError("Summary output cannot overlap source runs or acquisition inputs.")
    original = {(row["participant"], row["visit"]): row for row in parent["recordings"]}
    repaired = {(row["participant"], row["visit"]): row for row in recovery["recordings"]}
    if (len(original) != len(parent["recordings"]) or len(repaired) != len(recovery["recordings"])
            or not original or not repaired or not set(repaired).issubset(original)
            or len({visit for _, visit in original}) != 1):
        raise ValueError("Require a unique parent selection and nonempty recovery subset for one visit.")
    missing_sleep = {key for key, row in original.items() if not runner._marker(parent_root, row, "sleep").exists()}
    missing_hrv = {key for key, row in original.items() if not runner._marker(parent_root, row, "hrv").exists()}
    if set(repaired) != missing_sleep or missing_hrv != missing_sleep:
        raise ValueError("Recovery must exactly cover missing parent sleep and dependent HRV stages; successful stages are preserved.")
    for key, row in repaired.items():
        if row != original[key]:
            raise ValueError("Recovery acquisition inventory or protocol window differs from parent.")
    for key, section, ignored in [
        ("sleep", "empatica_sleep", {"output_root"}),
        ("hrv", "heart_rate_variability", {"output_root", "sleep_output_root"}),
    ]:
        settings = []
        for description in (parent, recovery):
            path = description["configurations"][key]
            expect(path)
            config = runner._read(path)[section]
            settings.append({name: value for name, value in config.items() if name not in ignored})
        if settings[0] != settings[1]:
            raise ValueError("Recovery changes analysis settings beyond its output roots: " + key)
    tracker = runner._read(parent["configurations"]["sleep"])["empatica_sleep"].get("recruitment_tracker_path")
    if tracker:
        expect(tracker)
        if any((row.get("recording_window") or {}).get("tracker_sha256") != runner._digest(tracker)
               for row in original.values()):
            raise ValueError("Recruitment tracker differs from saved protocol windows.")
    expect(parent["configurations"]["heart_rate"])
    loaded, providers = {}, []

    def completion(root, row, stage):
        path = runner._marker(root, row, stage)
        if str(path) in loaded:
            return loaded[str(path)]
        blob = path.read_bytes()
        record = json.loads(blob)
        if (record.get("signature") != manifests[root]["signature"]
                or record.get("status") not in {"completed", "skipped"}):
            raise ValueError("Unverified saved stage identity/status: " + str(path))
        expect(path, hashlib.sha256(blob).hexdigest())
        dependencies = record.get("dependencies", {})
        wanted = {str(runner._marker(root, row, "sleep"))} if stage == "hrv" else set()
        if set(dependencies) != wanted:
            raise ValueError("Unexpected stage dependencies: " + str(path))
        for name, digest in {**record["outputs"], **dependencies}.items():
            if not Path(name).resolve().is_relative_to(root):
                raise ValueError("Stage evidence escapes its owned source run.")
            expect(name, digest)
        if stage == "hrv":
            completion(root, row, "sleep")
        loaded[str(path)] = record
        return record

    for key, row in sorted(original.items()):
        for stage in runner.CORE_STAGES[:3]:
            root = recovery_root if key in repaired and stage in {"sleep", "hrv"} else parent_root
            record = completion(root, row, stage)
            providers.append({"participant": key[0], "visit": key[1], "stage": stage,
                              "source_root": str(root), "source_signature": manifests[root]["signature"],
                              "status": record["status"], "completion": str(runner._marker(root, row, stage))})

    def verify():
        with ThreadPoolExecutor(max_workers=4) as pool:
            actual = pool.map(runner._digest, expected)
            for name, digest in zip(expected, actual):
                if digest != expected[name]:
                    raise ValueError("Source evidence changed or fails its completion hash: " + name)

    verify()
    summary = {"status": "planned", "source_root": str(parent_root), "source_signature": parent["signature"],
               "recovery_root": str(recovery_root), "recovery_signature": recovery["signature"],
               "output_root": str(output_root), "participants": sorted({p for p, _ in original}),
               "recovered_participants": sorted({p for p, _ in repaired}), "stage_providers": providers,
               "aggregation_policy": runner.AGGREGATION_POLICY, "sleep_wear_policy": runner.SLEEP_WEAR_POLICY,
               "inference_executed": False, "source_stage_signatures_retained": True}
    if not write:
        return summary
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="." + output_root.name + ".staging-", dir=output_root.parent))
    try:
        # A persistent read-only source view keeps all old completion identities
        # and physiological predictions intact. Only new exports are calculated.
        view = staging / "saved_results_view"
        links = {}
        for key, row in sorted(original.items()):
            relative = Path(key[0]) / key[1] / "Empatica"
            wrist = view / "wrist" / relative
            wrist.mkdir(parents=True)
            sleep_root = recovery_root if key in repaired else parent_root
            mappings = [(wrist / "sleep_circadian", sleep_root / "wrist" / relative / "sleep_circadian")]
            hr_settings = runner._read(parent["configurations"]["heart_rate"])["heart_rate"]
            hr_subdir = hr_settings.get("output_subdir", "beliefppg")
            mappings.append((wrist / hr_subdir, parent_root / "wrist" / relative / hr_subdir))
            hrv_root = recovery_root if key in repaired else parent_root
            mappings.append((view / "hrv" / relative, hrv_root / "hrv" / relative))
            for link, target in mappings:
                link.parent.mkdir(parents=True, exist_ok=True)
                if target.is_dir():
                    link.symlink_to(target, target_is_directory=True)
                    links[str(link.relative_to(staging))] = str(target)
                else:
                    # A legitimate skipped cardiac stage may have no output directory.
                    link.mkdir()
        runner._aggregate(dict(parent, output_root=str(staging), wrist_output_root=str(view / "wrist"),
                               hrv_output_root=str(view / "hrv")))
        # Metadata must reference the published view, never its temporary name.
        for path in (staging / "aggregation").rglob("*.json"):
            payload = path.read_text().replace(str(staging), str(output_root))
            path.write_text(payload)
        verify()
        outputs = {str(path.relative_to(staging)): runner._digest(path)
                   for path in (staging / "aggregation").rglob("*") if path.is_file()}
        code = [Path(__file__), Path(runner.__file__), *sorted((runner.PROJECT_ROOT / "src").rglob("*.py"))]
        runner._write(staging / "empatica_aggregation_refresh.json", {
            **summary, "status": "completed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": expected, "outputs": outputs, "saved_result_links": links,
            "aggregation_code_sha256": {str(path.relative_to(runner.PROJECT_ROOT)): runner._digest(path) for path in code},
            "scope": "Federated exports only; source stages retain their own signatures and output locations.",
        })
        if output_root.exists():
            raise FileExistsError("Summary destination was created concurrently.")
        os.rename(staging, output_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {**summary, "status": "completed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", required=True)
    parser.add_argument("--recovery-run", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--run", action="store_true", help="Write new exports; otherwise verify and print a read-only plan.")
    args = parser.parse_args()
    print(runner._json(refresh(args.parent_run, args.recovery_run, args.output_root, write=args.run)))


if __name__ == "__main__":
    main()
