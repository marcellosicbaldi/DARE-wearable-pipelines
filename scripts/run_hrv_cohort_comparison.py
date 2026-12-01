#!/usr/bin/env python3
"""Checkpointed full-cohort ACC+SQA extraction, one selected SPT at a time."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dare_wearables.common.output_state import signature
from dare_wearables.common.recording import timestamp_in_timezone
from dare_wearables.wrist.heart_rate_variability.config import HRVConfig
from dare_wearables.wrist.heart_rate_variability import paper, pipeline
from dare_wearables.wrist.heart_rate_variability.sqa import load_sqa

_MODEL = None
ADAPTER = {"revision": 1, "bounds": "frozen existing sleep-selector SPTs, one night per checkpoint",
           "source_times": "native aware instants retained; naive local times localized in configured zone",
           "unresolved_dst": "ambiguous/nonexistent naive sample times excluded, never guessed or shifted",
           "raw_loading": "one full native source load per subject; bounded crop before localization",
           "metrics": "unchanged acc_sqa_5min revision 2"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def identity(path, *, hashed=False):
    p = Path(path).resolve()
    stat = p.stat()
    result = {"path": str(p), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if hashed:
        result["sha256"] = digest(p)
    return result


def assert_identity(record):
    if identity(record["path"]) != {k: record[k] for k in ("path", "size", "mtime_ns")}:
        raise RuntimeError("Frozen source identity changed: " + record["path"])
    if "sha256" in record and digest(record["path"]) != record["sha256"]:
        raise RuntimeError("Frozen source checksum changed: " + record["path"])


def clock_key(start, end):
    # Sleep-selector and historical bounds use the same stored local convention.
    return str(pd.Timestamp(start)), str(pd.Timestamp(end))


def freeze_inventory(config):
    subjects = []
    for ppg in sorted(Path(config.input_root).glob(f"*/{config.visit}/{config.sensor}/ppg.parquet")):
        sensor = ppg.parent
        participant = sensor.parents[1].name
        acc = sensor/"acc.parquet"
        if not acc.exists():
            subjects.append({"participant": participant, "status": "missing_acc", "nights": []})
            continue
        nights, source, kind = pipeline._load_selected_sleep_windows(
            sleep_output_root=config.sleep_output_root or config.input_root,
            sleep_windows_path=config.sleep_windows_path, output_root=config.output_root,
            participant=participant, visit=config.visit, sensor=config.sensor,
            sleep_output_subdir=config.sleep_output_subdir, sleep_output_filename=config.sleep_output_filename,
            sleep_guider_priority=config.sleep_guider_priority, sleep_subject_col="subject",
            sleep_start_col="spt_start_sleeplog", sleep_end_col="spt_end_sleeplog")
        old_csv = sensor/"hrv/hrv_night.csv"
        old_sleep = sensor/"hrv/hrv_sleep_windows_selected.csv"
        historical = {}
        if old_sleep.exists():
            old_nights = pd.read_csv(old_sleep)
            historical = {clock_key(r.spt_start, r.spt_end): i+1
                          for i, r in enumerate(old_nights.itertuples(index=False))}
        selected = []
        for day, row in enumerate(nights.to_dict("records"), 1):
            row = json.loads(json.dumps(row, default=str))
            selected.append({"day": day, "legacy_day": historical.get(clock_key(row["spt_start"], row["spt_end"])),
                             "night": row})
        sources = {"ppg": identity(ppg), "acc": identity(acc)}
        if source is not None and Path(source).exists():
            sources["sleep"] = identity(source, hashed=True)
        if old_csv.exists():
            sources["legacy_windows"] = identity(old_csv, hashed=True)
        if old_sleep.exists():
            sources["legacy_sleep"] = identity(old_sleep, hashed=True)
        subjects.append({"participant": participant, "status": "eligible" if len(nights) else "no_sleep_windows",
                         "sleep_source_kind": kind, "sources": sources, "nights": selected})
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "visit": config.visit,
            "input_root": str(config.input_root), "adapter": ADAPTER,
            "n_subjects": len(subjects), "n_nights": sum(len(s["nights"]) for s in subjects),
            "subjects": subjects}


def bounded_frame(frame, start, end, zone):
    """Retain known physical instants; unknown DST-fold times create real holes."""
    if frame.index.tz is None:
        left, right = start.tz_convert(zone).tz_localize(None), end.tz_convert(zone).tz_localize(None)
    else:
        left, right = start, end
    local = frame.loc[(frame.index >= left) & (frame.index < right)].copy()
    count = len(local)
    if local.index.tz is None:
        converted = local.index.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        valid = ~converted.isna()
        local = local.loc[valid].copy()
        local.index = converted[valid]
    else:
        local.index = local.index.tz_convert(zone)
    return local, {"n_raw_selected_samples": count, "n_unresolved_local_samples": count-len(local),
                   "n_retained_timestamp_samples": len(local)}


def init_worker(cache):
    global _MODEL
    import torch
    torch.set_num_threads(1)
    _MODEL = load_sqa(cache)


def check_night_cache(folder, key):
    try:
        record = json.loads((folder/"night_completion.json").read_text())
        return (record["key"] == key and record["status"] == "completed"
                and all(digest(folder/name) == value for name, value in record["outputs"].items()))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def consolidate_subject(subject, config, run_root, statuses):
    participant = subject["participant"]
    target = run_root/"silver"/participant/config.visit/config.sensor/config.output_subdir
    target.mkdir(parents=True, exist_ok=True)
    candidates = []
    selected = []
    for spec in subject["nights"]:
        row = spec["night"].copy()
        for field in ("spt_start", "spt_end"):
            try:
                row[field] = timestamp_in_timezone(row[field], config.timezone)
            except Exception:
                row[field] = pd.NaT
        selected.append(row)
    for status in statuses:
        if status["status"] != "completed":
            continue
        file = Path(status["output_dir"])/"hrv_windows_all.csv"
        frame = pd.read_csv(file)
        frame["day"] = status["day"]
        candidates.append(frame)
    all_windows = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame(columns=paper.WINDOW_COLUMNS)
    retained = all_windows.retained.astype(str).str.lower().eq("true")
    all_windows["retained"] = retained
    # Summaries integrate physical instants, including DST offsets, as UTC.
    for column in ("window_start", "window_end"):
        all_windows[column] = pd.to_datetime(all_windows[column], utc=True, format="mixed")
    selected_frame = pd.DataFrame(selected)
    if selected:
        nightly, summary = paper.summarize_windows(all_windows, selected_frame, participant, config.visit)
    else:
        nightly = pd.DataFrame(columns=["participant", "visit", "day", "n_retained_windows"])
        summary = pd.DataFrame([{"subject": participant, "visit": config.visit, "hrv_method": paper.METHOD,
                                 "hrv_n_windows": 0, "hrv_n_valid_nights": 0}])
    status_map = {s["day"]: s for s in statuses}
    if len(nightly):
        nightly["processing_status"] = nightly.day.map(lambda d: status_map[d]["status"])
        nightly["processing_error"] = nightly.day.map(lambda d: status_map[d].get("error", ""))
        nightly["unresolved_ppg_timestamp_samples"] = nightly.day.map(lambda d: status_map[d].get("timestamp_qc", {}).get("ppg", {}).get("n_unresolved_local_samples", 0))
    files = {"hrv_windows_all.csv": all_windows, "hrv_night.csv": all_windows.loc[retained],
             "hrv_sleep_windows_selected.csv": selected_frame, "hrv_nightly_summary.csv": nightly,
             "hrv_participant_summary.csv": summary, "night_output_index.csv": pd.DataFrame(statuses)}
    for name, frame in files.items():
        frame.to_csv(target/name, index=False)
    result = {"participant": participant, "visit": config.visit, "status": "completed",
              "n_nights": len(statuses), "n_completed_nights": sum(s["status"] == "completed" for s in statuses),
              "n_failed_nights": sum(s["status"] != "completed" for s in statuses),
              "n_retained_windows": int(retained.sum()), "output_dir": str(target)}
    if not statuses:
        result["status"] = subject["status"]
    elif result["n_failed_nights"]:
        result["status"] = "completed_with_failed_nights"
    atomic_json(target/"cohort_subject_completion.json", {**result,
                "outputs": {name: digest(target/name) for name in files},
                "night_completion_sha256": {str(s["day"]): s.get("completion_sha256") for s in statuses}})
    return result


def process_subject(subject, config_values, run_root_string, workflow):
    config = HRVConfig(**config_values)
    run_root = Path(run_root_string)
    participant = subject["participant"]
    progress = run_root/"progress"/(participant+".json")
    log_path = run_root/"logs"/(participant+".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    statuses = []
    started = time.monotonic()
    try:
        with log_path.open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            print(f"Starting {participant}", flush=True)
            for source in subject.get("sources", {}).values():
                assert_identity(source)
            raw = None
            for spec in subject["nights"]:
                day = spec["day"]
                folder = run_root/"night_runs"/participant/f"night_{day:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                config.participant = participant
                config.output_root = folder/"silver"
                config.skip_existing = False  # Workflow cache includes the bounded-reader policy.
                key = signature({"workflow": workflow, "config": asdict(config), "night": spec},
                                [s["path"] for s in subject["sources"].values()])
                if check_night_cache(folder, key):
                    record = json.loads((folder/"night_completion.json").read_text())
                    status = record["result"]
                    status["reused"] = True
                    status["completion_sha256"] = digest(folder/"night_completion.json")
                    statuses.append(status)
                    atomic_json(progress, {"participant": participant, "done": len(statuses), "total": len(subject["nights"]),
                                           "failed": sum(s["status"] != "completed" for s in statuses), "last_day": day})
                    continue
                status = {"participant": participant, "day": day, "legacy_day": spec.get("legacy_day"),
                          "status": "failed", "source_night_id": spec["night"]["source_night_id"]}
                try:
                    start = timestamp_in_timezone(spec["night"]["spt_start"], config.timezone)
                    end = timestamp_in_timezone(spec["night"]["spt_end"], config.timezone)
                    if raw is None:
                        raw = {name: pd.read_parquet(subject["sources"][name]["path"]).sort_index()
                               for name in ("ppg", "acc")}
                    ppg, ppg_qc = bounded_frame(raw["ppg"], start, end, config.timezone)
                    acc, acc_qc = bounded_frame(raw["acc"], start, end, config.timezone)
                    status["timestamp_qc"] = {"ppg": ppg_qc, "acc": acc_qc}
                    source = Path(subject["sources"]["sleep"]["path"])
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(pipeline, "_load_selected_sleep_windows",
                            return_value=(pd.DataFrame([spec["night"]]), source, subject["sleep_source_kind"])))
                        stack.enter_context(patch.object(pipeline, "load_ppg", return_value=ppg))
                        stack.enter_context(patch.object(pipeline, "load_acc", return_value=acc))
                        stack.enter_context(patch.object(paper, "load_sqa", return_value=_MODEL))
                        result = pipeline.run_hrv_pipeline_from_config(config)
                    if result["status"] != "completed":
                        raise RuntimeError(result.get("reason", "Night did not complete"))
                    status.update(status="completed", output_dir=str(result["output_dir"]),
                                  n_retained_windows=result["n_hrv_windows"], n_candidates=result["n_candidate_windows"])
                    paths = [p for p in (folder/"silver").rglob("*") if p.is_file()]
                    record = {"key": key, "status": "completed", "adapter": ADAPTER, "result": status,
                              "outputs": {str(p.relative_to(folder)): digest(p) for p in paths}}
                    atomic_json(folder/"night_completion.json", record)
                    status["completion_sha256"] = digest(folder/"night_completion.json")
                except Exception as exc:
                    status["error"] = type(exc).__name__+": "+str(exc)
                    print(traceback.format_exc(), flush=True)
                    atomic_json(folder/"night_failure.json", status)
                statuses.append(status)
                atomic_json(progress, {"participant": participant, "done": len(statuses), "total": len(subject["nights"]),
                                       "failed": sum(s["status"] != "completed" for s in statuses), "last_day": day})
            for source in subject.get("sources", {}).values():
                assert_identity(source)
            result = consolidate_subject(subject, config, run_root, statuses)
            result["elapsed_seconds"] = time.monotonic()-started
            atomic_json(progress, {**result, "done": len(statuses), "total": len(subject["nights"])})
            return result
    except Exception as exc:
        result = {"participant": participant, "status": "failed", "error": type(exc).__name__+": "+str(exc),
                  "n_nights": len(subject["nights"]), "n_completed_nights": sum(s["status"] == "completed" for s in statuses),
                  "n_failed_nights": len(subject["nights"])-sum(s["status"] == "completed" for s in statuses)}
        atomic_json(progress, result)
        return result


def auto_workers():
    try:
        memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())/2**30
    except Exception:
        memory = 16.
    return min(4, max(1, int((memory-8)//6)), max(1, (os.cpu_count() or 2)//2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    config = HRVConfig.from_toml(args.config)
    if config.method != paper.METHOD:
        raise ValueError("Select acc_sqa_5min explicitly")
    if args.inventory_only:
        inventory = freeze_inventory(config)
        atomic_json(args.inventory, inventory)
        print(json.dumps({k: inventory[k] for k in ("n_subjects", "n_nights", "visit")}))
        return
    if args.run_root is None:
        raise ValueError("An explicit new run-root is required")
    inventory = json.loads(args.inventory.read_text())
    config.sqa_cache_dir = args.model_cache.resolve()
    run_root = args.run_root.resolve()
    if Path(config.input_root).resolve() == run_root or run_root.is_relative_to(Path(config.input_root).resolve()):
        raise ValueError("Run root must be outside the original silver tree")
    run_root.mkdir(parents=True, exist_ok=True)
    versions = {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "neurokit2", "torch")}
    source_root = Path(paper.__file__).resolve().parents[2]
    code_paths = [Path(__file__), *sorted((source_root/"wrist/heart_rate_variability").glob("*.py")),
                  source_root/"common/recording.py", source_root/"common/output_state.py"]
    workflow = {"code_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p) for p in code_paths},
                "inventory_sha256": digest(args.inventory), "adapter": ADAPTER,
                "versions": versions, "python": platform.python_version(), "frozen": paper.FROZEN}
    marker = run_root/"run_manifest.json"
    if marker.exists():
        old = json.loads(marker.read_text())
        if old["workflow"] != workflow:
            raise ValueError("Run identity changed; choose a new run root")
    workers = args.workers or auto_workers()
    manifest = {"workflow": workflow, "inventory": inventory, "workers": workers,
                "started_utc": datetime.now(timezone.utc).isoformat(), "complete": False}
    atomic_json(marker, manifest)
    atomic_json(run_root/"inventory.json", inventory)
    print(f"Starting {inventory['n_subjects']} subjects / {inventory['n_nights']} nights with {workers} workers", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=(str(args.model_cache),)) as executor:
        pending = {executor.submit(process_subject, subject, asdict(config), str(run_root), workflow): subject["participant"]
                   for subject in inventory["subjects"]}
        while pending:
            done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                participant = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"participant": participant, "status": "worker_failed", "error": str(exc)}
                results.append(result)
                pd.DataFrame(results).to_csv(run_root/"cohort_status.csv", index=False)
                print(json.dumps(result, default=str), flush=True)
            progress = []
            for path in (run_root/"progress").glob("*.json"):
                try:
                    progress.append(json.loads(path.read_text()))
                except (OSError, ValueError):
                    pass
            summary = {"subjects_finished": len(results), "subjects_total": inventory["n_subjects"],
                       "nights_finished": sum(p.get("done", 0) for p in progress), "nights_total": inventory["n_nights"],
                       "failed_nights": sum(p.get("failed", p.get("n_failed_nights", 0)) for p in progress),
                       "updated_utc": datetime.now(timezone.utc).isoformat()}
            atomic_json(run_root/"progress.json", summary)
            if not done:
                print(json.dumps(summary), flush=True)
    manifest.update(complete=True, finished_utc=datetime.now(timezone.utc).isoformat(), results=results)
    atomic_json(marker, manifest)
    print("Cohort extraction finished", flush=True)


if __name__ == "__main__":
    main()
