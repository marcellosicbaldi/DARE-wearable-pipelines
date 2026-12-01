#!/usr/bin/env python3
"""Recover failed cohort nights conservatively and assemble an audited final view."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_hrv_cohort_comparison as batch

ORIGINAL_BOUNDED_FRAME = batch.bounded_frame
AUDITS = []
CADENCE_AUDITS = []
QUARANTINE_CADENCE = False
RECOVERY_POLICY = {
    "revision": 2,
    "identical_duplicates": "one row per native timestamp retained only when every signal column agrees",
    "conflicting_duplicates": "all rows at a timestamp with conflicting values excluded; gaps remain explicit",
    "mixed_cadence": "only for failed cadence checks: retain maximal native 64-Hz runs of at least 300 s; exclude all other samples without resampling or selecting interleaved grids",
    "other_processing": "unchanged ACC+SQA profile and unknown-DST exclusion; no interpolation of waveform or time",
}


def quarantine_cadence(frame):
    """Keep only intact native runs capable of containing a full HRV window."""
    if not len(frame):
        return frame, {"cadence_rows_excluded": 0, "cadence_runs_retained": 0}, pd.DataFrame()
    good = np.isclose(np.diff(frame.index.asi8)/1e9, 1/64, rtol=batch.paper.FROZEN["cadence_rtol"],
                      atol=batch.paper.FROZEN["cadence_atol_seconds"])
    edges = np.r_[0, np.flatnonzero(~good)+1, len(frame)]
    lengths = np.diff(edges)
    keep_run = lengths/64 >= 300
    keep = np.repeat(keep_run, lengths)
    blocks = np.r_[0, np.flatnonzero(keep[1:] != keep[:-1])+1, len(frame)]
    audit = pd.DataFrame({"start": frame.index[blocks[:-1]], "end_inclusive": frame.index[blocks[1:]-1],
                          "n_samples": np.diff(blocks), "retained": keep[blocks[:-1]]})
    return frame.loc[keep].copy(), {"cadence_rows_excluded": int((~keep).sum()),
                                   "cadence_runs_retained": int(keep_run.sum())}, audit


def deduplicate_frame(frame):
    duplicate = frame.index.duplicated(keep=False)
    counts = frame.loc[duplicate].groupby(level=0, sort=False).size()
    if not duplicate.any():
        return frame, {"duplicate_timestamp_groups": 0, "conflicting_timestamp_groups": 0,
                       "collapsed_identical_rows": 0, "conflicting_rows_excluded": 0,
                       "total_duplicate_rows_removed": 0}, pd.DataFrame(columns=["timestamp", "n_rows", "conflicting"])
    grouped = frame.loc[duplicate].groupby(level=0, sort=False)
    conflicts = grouped.nunique(dropna=False).gt(1).any(axis=1)
    conflicting_times = conflicts.index[conflicts]
    conflicting_rows = frame.index.isin(conflicting_times)
    keep = ~frame.index.duplicated(keep="first") & ~conflicting_rows
    removed = int((~keep).sum())
    n_conflict = int(conflicting_rows.sum())
    audit = pd.DataFrame({"timestamp": counts.index, "n_rows": counts.to_numpy(),
                          "conflicting": conflicts.reindex(counts.index).to_numpy()})
    result = frame.loc[keep].copy()
    if result.index.has_duplicates or not result.index.is_monotonic_increasing:
        raise ValueError("Duplicate recovery did not produce unique ordered native timestamps")
    return result, {"duplicate_timestamp_groups": len(counts), "conflicting_timestamp_groups": int(conflicts.sum()),
                    "collapsed_identical_rows": removed-n_conflict, "conflicting_rows_excluded": n_conflict,
                    "total_duplicate_rows_removed": removed}, audit


def recovery_bounded_frame(frame, start, end, zone):
    local, qc = ORIGINAL_BOUNDED_FRAME(frame, start, end, zone)
    clean, duplicate_qc, audit = deduplicate_frame(local)
    if len(audit):
        audit["stream"] = "ppg" if "ppg" in frame else "acc"
        AUDITS.append(audit)
    cadence_qc = {"cadence_rows_excluded": 0, "cadence_runs_retained": 0}
    if QUARANTINE_CADENCE:
        clean, cadence_qc, cadence_audit = quarantine_cadence(clean)
        if len(cadence_audit):
            cadence_audit["stream"] = "ppg" if "ppg" in frame else "acc"
            CADENCE_AUDITS.append(cadence_audit)
    return clean, {**qc, **duplicate_qc, **cadence_qc, "n_retained_timestamp_samples": len(clean)}


def original_status(root, participant, spec):
    folder = root/"night_runs"/participant/f"night_{spec['day']:03d}"
    completion = folder/"night_completion.json"
    if completion.exists():
        record = json.loads(completion.read_text())
        for name, value in record["outputs"].items():
            # Verify the calculation/report inputs; the extraction already hashed all diagnostics.
            if Path(name).suffix in (".csv", ".json") and batch.digest(folder/name) != value:
                raise ValueError("Modified completed night calculation output")
        result = record["result"].copy()
        result["completion_sha256"] = batch.digest(completion)
        result["completion_path"] = str(completion)
        result["recovered"] = False
        return result
    failure = folder/"night_failure.json"
    if failure.exists():
        result = json.loads(failure.read_text())
    else:
        result = {"participant": participant, "day": spec["day"], "status": "failed",
                  "error": "No completed night checkpoint"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--merged-root", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    args = parser.parse_args()
    root, recovery_root, merged_root = args.run_root.resolve(), args.recovery_root.resolve(), args.merged_root.resolve()
    original = json.loads((root/"run_manifest.json").read_text())
    if not original.get("complete"):
        raise ValueError("Wait for the original cohort to finish before creating the final recovered view")
    config = batch.HRVConfig.from_toml(args.config)
    config.sqa_cache_dir = args.model_cache.resolve()
    inventory = original["inventory"]
    workflow = {"original_workflow": original["workflow"], "original_run_sha256": batch.digest(root/"run_manifest.json"),
                "recovery_policy": RECOVERY_POLICY, "recovery_script_sha256": batch.digest(__file__)}
    recovery_root.mkdir(parents=True, exist_ok=True)
    merged_root.mkdir(parents=True, exist_ok=True)
    manifest = {"workflow": workflow, "inventory": inventory, "complete": False,
                "parent_run": str(root), "recovery_root": str(recovery_root), "recoveries": [], "results": []}
    batch.atomic_json(merged_root/"run_manifest.json", manifest)
    all_statuses = {}
    for subject in inventory["subjects"]:
        all_statuses[subject["participant"]] = [original_status(root, subject["participant"], spec) for spec in subject["nights"]]
    failed = [(subject, spec, status) for subject in inventory["subjects"]
              for spec, status in zip(subject["nights"], all_statuses[subject["participant"]])
              if status["status"] != "completed"]
    print(f"Recovering {len(failed)} failed nights", flush=True)
    if failed:
        batch.init_worker(str(args.model_cache))
    for subject, spec, old_status in failed:
        global AUDITS, CADENCE_AUDITS, QUARANTINE_CADENCE
        AUDITS = []
        CADENCE_AUDITS = []
        QUARANTINE_CADENCE = "configured sample frequency" in old_status.get("error", "")
        participant, original_day = subject["participant"], spec["day"]
        print(f"Recovering {participant} night {original_day}: {old_status.get('error', '')}", flush=True)
        case_root = recovery_root/participant/f"night_{original_day:03d}"
        one_night = {**spec, "day": 1}
        case = {**subject, "nights": [one_night]}
        with patch.object(batch, "bounded_frame", side_effect=recovery_bounded_frame):
            result = batch.process_subject(case, asdict(config), str(case_root), workflow)
        path = case_root/"night_runs"/participant/"night_001/night_completion.json"
        if path.exists():
            replacement = json.loads(path.read_text())["result"].copy()
            replacement.update(day=original_day, recovered=True, original_error=old_status.get("error", ""),
                               completion_sha256=batch.digest(path), completion_path=str(path))
            replacement["quarantined_cadence"] = QUARANTINE_CADENCE
            for kind, audits in (("duplicate_timestamp", AUDITS), ("cadence_support", CADENCE_AUDITS)):
                audit_path = case_root/(kind+"_audit.parquet")
                if audits:
                    pd.concat(audits, ignore_index=True).to_parquet(audit_path, index=False)
                if audit_path.exists():
                    replacement[kind+"_audit_path"] = str(audit_path)
                    replacement[kind+"_audit_sha256"] = batch.digest(audit_path)
            all_statuses[participant] = [replacement if status["day"] == original_day else status
                                         for status in all_statuses[participant]]
            manifest["recoveries"].append(replacement)
        else:
            manifest["recoveries"].append({"participant": participant, "day": original_day,
                                            "status": "failed", "result": result})
        batch.atomic_json(merged_root/"run_manifest.json", manifest)
    for subject in inventory["subjects"]:
        participant = subject["participant"]
        statuses = all_statuses[participant]
        result = batch.consolidate_subject(subject, config, merged_root, statuses)
        folder = Path(result["output_dir"])
        marker_path = folder/"cohort_subject_completion.json"
        marker = json.loads(marker_path.read_text())
        marker["night_completion_paths"] = {str(s["day"]): s.get("completion_path") for s in statuses}
        nightly_path = folder/"hrv_nightly_summary.csv"
        nightly = pd.read_csv(nightly_path)
        if len(nightly):
            mapping = {s["day"]: s for s in statuses}
            nightly["recovered_night"] = nightly.day.map(lambda d: mapping[d].get("recovered", False))
            nightly["recovered_source_duplicates"] = nightly.day.map(lambda d: any(
                qc.get("total_duplicate_rows_removed", 0) > 0 for qc in mapping[d].get("timestamp_qc", {}).values()))
            nightly["quarantined_cadence"] = nightly.day.map(lambda d: mapping[d].get("quarantined_cadence", False))
            for name in ("total_duplicate_rows_removed", "conflicting_timestamp_groups", "conflicting_rows_excluded",
                         "cadence_rows_excluded", "cadence_runs_retained"):
                nightly["ppg_"+name] = nightly.day.map(lambda d: mapping[d].get("timestamp_qc", {}).get("ppg", {}).get(name, 0))
            nightly.to_csv(nightly_path, index=False)
            marker["outputs"][nightly_path.name] = batch.digest(nightly_path)
        batch.atomic_json(marker_path, marker)
        manifest["results"].append(result)
    pd.DataFrame(manifest["results"]).to_csv(merged_root/"cohort_status.csv", index=False)
    batch.atomic_json(merged_root/"night_sources.json", all_statuses)
    manifest["complete"] = True
    batch.atomic_json(merged_root/"run_manifest.json", manifest)
    print(json.dumps({"subjects": len(manifest["results"]), "recovered_nights": sum(r.get("status") == "completed" for r in manifest["recoveries"]),
                      "remaining_failed_nights": sum(r["n_failed_nights"] for r in manifest["results"])}, indent=2), flush=True)


if __name__ == "__main__":
    main()
