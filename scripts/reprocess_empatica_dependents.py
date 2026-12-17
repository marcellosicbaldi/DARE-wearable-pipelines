#!/usr/bin/env python3
"""Plan or run explicitly selected analyses from reconstructed Empatica inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import tomllib
import traceback
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from dare_wearables.common.time import TIME_POLICY
from dare_wearables.common.output_state import _digest
from dare_wearables.aggregation.sleep import SLEEP_WEAR_POLICY

CORE_STAGES = ("sleep", "heart-rate", "hrv", "aggregate")
STAGES = (*CORE_STAGES, "sleepnet", "wav2sleep")
AGGREGATION_POLICY = "empatica-observed-domain-exports-v2"


def _read(path):
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def _json(value):
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(_json(value) + "\n")
    temp.replace(path)


def _path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def plan(config_path):
    """Validate schemas, explicit selection and destinations without writing."""
    import importlib
    import pyarrow.parquet as pq
    for package in ("dare_wearables", "fallspredict_gp_pipeline"):
        location = Path(importlib.import_module(package).__file__).resolve()
        if not location.is_relative_to(PROJECT_ROOT / "src"):
            raise RuntimeError("Restart the notebook kernel and use the DST worktree source before processing.")
    options = _read(config_path)["empatica_dependents"]
    source, output = _path(options["input_root"]), _path(options["output_root"])
    wrist_output, hrv_output = output / "wrist", output / "hrv"
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Input and analysis roots must be separate, nonoverlapping directories.")
    participants = options.get("participant_ids", [])
    if not participants or len(set(participants)) != len(participants):
        raise ValueError("Provide an explicit, unique participant_ids list; empty never means all.")
    visit = options.get("visit", "T0")
    if any(not str(p).isdigit() for p in participants) or visit not in {"T0", "T1"}:
        raise ValueError("Invalid participant/visit selection.")
    pilots = options.get("pilot_participant_ids") or participants[:2]
    if set(pilots) - set(participants):
        raise ValueError("Pilot subjects must be part of the explicit selection.")
    configurations = {}
    for stage, section in (("sleep", "empatica_sleep"), ("heart_rate", "heart_rate"),
                           ("hrv", "heart_rate_variability")):
        path = _path(options[f"{stage}_config"])
        settings = _read(path)[section]
        input_key = "silver_root" if stage == "sleep" else "input_root"
        expected_output = hrv_output if stage == "hrv" else wrist_output
        if _path(settings[input_key]) != source or _path(settings["output_root"]) != expected_output:
            raise ValueError(f"{stage} must use the configured reconstructed inputs and analysis root.")
        if settings.get("sensor", "Empatica") != "Empatica":
            raise ValueError("All stages must process Empatica.")
        for key in ("output_subdir", "burst_output_subdir", "sleep_output_subdir"):
            if settings.get(key):
                subdir = Path(settings[key])
                if subdir.is_absolute() or ".." in subdir.parts:
                    raise ValueError("Stage subdirectories must stay inside the new analysis root.")
        if stage == "sleep" and (settings.get("lb_tib_csv_path") or settings.get("sleep_wake_algorithm", "vh2015") != "vh2015"):
            raise ValueError("Core sleep must use VH2015 without an unverified lower-back guider.")
        if stage == "hrv" and (_path(settings.get("sleep_output_root", source)) != wrist_output or settings.get("sleep_windows_path")):
            raise ValueError("HRV must select SPTs from the new sleep outputs, without a legacy fallback.")
        if settings.get("visit", visit) != visit or (stage == "heart_rate" and settings.get("visits", [visit]) != [visit]):
            raise ValueError("Stage configurations must match the selected visit and its diary.")
        configurations[stage] = str(path)
    tracker = _read(configurations["sleep"])["empatica_sleep"].get("recruitment_tracker_path")
    if tracker:
        for stage, section in (("heart_rate", "heart_rate"), ("hrv", "heart_rate_variability")):
            if _read(configurations[stage])[section].get("recruitment_tracker_path") != tracker:
                raise ValueError("Sleep, HR and HRV must use the same recruitment tracker.")
    rows, identities = [], []
    for participant in participants:
        folder = source / participant / visit / "Empatica"
        report_path = folder / "empatica_conversion.json"
        report = json.loads(report_path.read_text())
        if report.get("time_policy") != TIME_POLICY or report.get("status") != "completed":
            raise ValueError(f"{participant}/{visit}: missing completed acquisition-time reconstruction.")
        samples = {}
        for name in ("acc", "ppg", "temp"):
            path = folder / f"{name}.parquet"
            parquet = pq.ParquetFile(path)
            metadata = json.loads(parquet.schema_arrow.metadata[b"pandas"])
            dtype = parquet.schema_arrow.field(metadata["index_columns"][0]).type
            if getattr(dtype, "tz", None) != "UTC" or not parquet.metadata.num_rows:
                raise ValueError(f"{participant}/{visit}/{name}: expected nonempty aware UTC observations.")
            stat = path.stat()
            identities.append((str(path), stat.st_size, stat.st_mtime_ns))
            samples[name] = parquet.metadata.num_rows
        identities.append((str(report_path), _digest(report_path)))
        from dare_wearables.wrist.data_io.recording_window import recording_window
        window = recording_window(folder / "acc.parquet", tracker, subject=participant, visit=visit)
        rows.append(dict(participant=participant, visit=visit, **samples,
                         recording_window=window.to_dict() if window else None))
    files = [Path(config_path).resolve(), *map(Path, configurations.values())]
    for key in ("sleepnet_config", "wav2sleep_config"):
        if options.get(key):
            configurations[key.removesuffix("_config")] = str(_path(options[key]))
            files.append(_path(options[key]))
    # Diary/tracker changes must also invalidate the run, not just TOML edits.
    shared = _read(configurations["sleep"])["empatica_sleep"]
    for key in ("diary_csv_path", "recruitment_tracker_path"):
        if shared.get(key):
            files.append(_path(shared[key]))
    code = [Path(__file__), *sorted((PROJECT_ROOT / "src").rglob("*.py"))]
    signature = hashlib.sha256(_json({
        "policy": TIME_POLICY, "inputs": identities,
        "aggregation_policy": AGGREGATION_POLICY, "sleep_wear_policy": SLEEP_WEAR_POLICY,
        "configuration": [(str(p), _digest(p)) for p in files],
        "code": [(str(p.relative_to(PROJECT_ROOT)), _digest(p)) for p in code],
    }).encode()).hexdigest()
    return dict(time_policy=TIME_POLICY, recording_window_policy="empatica-tracker-first-acc-168h-v1" if tracker else None,
                signature=signature, input_root=str(source),
                aggregation_policy=AGGREGATION_POLICY, sleep_wear_policy=SLEEP_WEAR_POLICY,
                output_root=str(output), configurations=configurations, recordings=rows,
                wrist_output_root=str(wrist_output), hrv_output_root=str(hrv_output),
                pilot_participant_ids=pilots,
                core_stages=list(CORE_STAGES), optional_stages=["sleepnet", "wav2sleep"],
                scope="Selected reconstructed recordings only; aggregate exports are a subset, not the full cohort.")


def _prepare(description):
    root = Path(description["output_root"])
    marker = root / "empatica_dependents_manifest.json"
    if marker.exists():
        if json.loads(marker.read_text())["signature"] != description["signature"]:
            raise ValueError("Inputs, configuration or code changed: choose a new analysis root.")
    elif root.exists() and any(p.name != ".DS_Store" for p in root.iterdir()):
        raise FileExistsError("Existing unowned analysis outputs are immutable: choose a new root.")
    else:
        _write(marker, description)
    return root


def _marker(root, row, stage):
    return root / "_rerun_status" / row["participant"] / row["visit"] / f"{stage}.json"


def _valid_completion(path, signature, seen=None):
    try:
        seen = set() if seen is None else seen
        path = str(path)
        if path in seen:
            return False
        seen = seen | {path}
        value = json.loads(Path(path).read_text())
        return (value["signature"] == signature
                and all(_digest(path) == digest for path, digest in value["outputs"].items())
                and all(_digest(path) == digest and _valid_completion(path, signature, seen)
                        for path, digest in value["dependencies"].items()))
    except (OSError, KeyError, ValueError):
        return False


def _finished(root, row, stage, signature):
    return _valid_completion(_marker(root, row, stage), signature)


def _output_hashes(root, row, stage, description):
    if stage == "aggregate":
        folder = root / "aggregation" / row["visit"]
        return {str(p): _digest(p) for p in folder.rglob("*") if p.is_file()}
    if stage not in CORE_STAGES[:3]:
        return {}
    stage_root = description["hrv_output_root"] if stage == "hrv" else description["wrist_output_root"]
    base = Path(stage_root) / row["participant"] / row["visit"] / "Empatica"
    if stage == "sleep":
        names = ["sleep_circadian"]
    else:
        section = "heart_rate" if stage == "heart-rate" else "heart_rate_variability"
        key = "heart_rate" if stage == "heart-rate" else "hrv"
        settings = _read(description["configurations"][key])[section]
        names = [settings.get("output_subdir", "beliefppg" if stage == "heart-rate" else "hrv")]
        if stage == "hrv":
            names.append(settings.get("burst_output_subdir", "nocturnal_bursts"))
    return {str(p): _digest(p) for name in names for p in (base / name).rglob("*") if p.is_file()}


def _record_stage(stage, row, description):
    participant, visit = row["participant"], row["visit"]
    configs = description["configurations"]
    if stage == "sleep":
        from fallspredict_gp_pipeline.config import EmpaticaSleepConfig
        from fallspredict_gp_pipeline.wrist.pipeline import run_sleep_and_circadian_from_config
        result = run_sleep_and_circadian_from_config(EmpaticaSleepConfig.from_toml(configs["sleep"]),
                                                    participant=participant, visit=visit)
        return {"status": "completed", "stage_status": result["stage_status"],
                "calibration_valid": result["info"].get("calibration_valid")}
    if stage == "heart-rate":
        from dare_wearables.wrist.heart_rate.config import HeartRateConfig
        from dare_wearables.wrist.heart_rate.pipeline import run_heart_rate_from_config
        result = run_heart_rate_from_config(HeartRateConfig.from_toml(configs["heart_rate"]), participant=participant, visit=visit)
    else:
        from dare_wearables.wrist.heart_rate_variability.config import HRVConfig
        from dare_wearables.wrist.heart_rate_variability.pipeline import run_hrv_pipeline_from_config
        result = run_hrv_pipeline_from_config(HRVConfig.from_toml(configs["hrv"]), participant=participant, visit=visit)
    return {key: result[key] for key in ("status", "reason", "output_dir", "output_path") if key in result}


def _aggregate(description):
    from dare_wearables.aggregation.sleep import write_sleep_exports
    from dare_wearables.aggregation.activity_intensity import write_activity_intensity_exports
    from dare_wearables.aggregation.hrv import write_hrv_exports
    from dare_wearables.aggregation.heart_rate import write_heart_rate_exports
    root = Path(description["output_root"])
    wrist, hrv = Path(description["wrist_output_root"]), Path(description["hrv_output_root"])
    selected = {row["participant"] for row in description["recordings"]}
    extra = {p.name for stage_root in (wrist, hrv) if stage_root.is_dir()
             for p in stage_root.iterdir() if p.is_dir() and p.name.isdigit()} - selected
    if extra:
        raise ValueError("Analysis root contains participants outside this explicit selection.")
    visit = description["recordings"][0]["visit"]
    destination = root / "aggregation" / visit
    sleep_subdir = Path("Empatica") / "sleep_circadian"
    missing = [subject for subject in sorted(selected)
               if not (wrist / subject / visit / sleep_subdir / "sleep_output_all_guiders.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing selected participant sleep outputs: {missing}")
    _, _, _, sleep = write_sleep_exports(
        wrist, visit=visit, output_dir=destination, sleep_subdir=sleep_subdir, min_wear_fraction=.85)
    if set(sleep.subject.astype(str)) != selected:
        raise ValueError("Sleep export discovery did not match the explicit participant selection.")
    write_activity_intensity_exports(wrist, visit=visit, output_dir=destination, activity_subdir=sleep_subdir)
    write_hrv_exports(hrv, visit=visit, output_dir=destination)
    tracker = _read(description["configurations"]["sleep"])["empatica_sleep"].get("recruitment_tracker_path")
    write_heart_rate_exports(wrist, sleep_windows_root=hrv, visit=visit, output_dir=destination, recruitment_tracker_path=tracker)
    _write(destination / "selection_scope.json", {"time_policy": TIME_POLICY,
            "aggregation_policy": AGGREGATION_POLICY, "sleep_wear_policy": SLEEP_WEAR_POLICY,
            "recordings": description["recordings"],
            "scope": "Subset replacement candidates; do not replace the complete cohort with these tables."})
    return {"status": "completed", "output_dir": str(destination)}


def refresh_aggregation(source_root, output_root, *, write=False):
    """Verify a completed run and rebuild domain exports in a new directory.

    Source stage signatures remain historical. Only aggregation uses the current
    policy; prediction files, calibration and sleep boundaries are never changed
    or re-signed. The new directory is an exports-only derivative of its parent.
    """
    source, destination = _path(source_root), _path(output_root)
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Refresh source and output directories must not overlap.")
    if destination.exists():
        raise FileExistsError("Choose a new refresh output directory; existing results are immutable.")
    manifest_path = source / "empatica_dependents_manifest.json"
    manifest_blob = manifest_path.read_bytes()
    parent = json.loads(manifest_blob)
    signature = parent["signature"]
    recordings = parent["recordings"]
    keys = [(row["participant"], row["visit"]) for row in recordings]
    if not keys or len(set(keys)) != len(keys) or len({visit for _, visit in keys}) != 1:
        raise ValueError("Refresh requires a nonempty unique selection with one visit.")
    if parent.get("time_policy") != TIME_POLICY or Path(parent["output_root"]).resolve() != source:
        raise ValueError("Refresh requires an owned UTC dependent-analysis run.")
    for key, subdir in (("wrist_output_root", "wrist"), ("hrv_output_root", "hrv")):
        if Path(parent[key]).resolve() != source / subdir:
            raise ValueError("Refresh stage roots must belong to the completed source run.")
    input_root = Path(parent["input_root"]).resolve()
    if input_root == destination or input_root in destination.parents or destination in input_root.parents:
        raise ValueError("Refresh outputs must not overlap reconstructed inputs.")

    evidence = {str(manifest_path)}
    expected_hashes = {str(manifest_path): hashlib.sha256(manifest_blob).hexdigest()}
    for row in recordings:
        for stage in CORE_STAGES[:3]:
            marker = _marker(source, row, stage)
            try:
                marker_blob = marker.read_bytes()
            except FileNotFoundError as error:
                raise ValueError(f"{row['participant']}/{row['visit']}: unverified {stage} completion.") from error
            if not _valid_completion(marker, signature):
                raise ValueError(f"{row['participant']}/{row['visit']}: unverified {stage} completion.")
            record = json.loads(marker_blob)
            if record.get("status") not in {"completed", "skipped"}:
                raise ValueError(f"Unexpected source stage status: {record.get('status')}")
            paths = [str(marker), *record["outputs"], *record["dependencies"]]
            if any(not Path(p).resolve().is_relative_to(source) for p in paths):
                raise ValueError("Completion evidence must stay inside the source run.")
            evidence.update(paths)
            recorded_hashes = {str(marker): hashlib.sha256(marker_blob).hexdigest(),
                               **record["outputs"], **record["dependencies"]}
            for name, digest in recorded_hashes.items():
                if name in expected_hashes and expected_hashes[name] != digest:
                    raise ValueError("Inconsistent source completion hashes.")
                expected_hashes[name] = digest
    for value in parent["configurations"].values():
        evidence.add(str(_path(value)))
    sleep_settings = _read(parent["configurations"]["sleep"])["empatica_sleep"]
    tracker = sleep_settings.get("recruitment_tracker_path")
    if tracker:
        tracker = _path(tracker)
        tracker_digest = _digest(tracker)
        if any((row.get("recording_window") or {}).get("tracker_sha256") != tracker_digest
               for row in recordings):
            raise ValueError("Recruitment tracker changed since the saved recording windows.")
        evidence.add(str(tracker))
    snapshot = {name: _digest(name) for name in sorted(evidence)}
    if any(snapshot[name] != digest for name, digest in expected_hashes.items()):
        raise ValueError("Source evidence no longer matches the verified completion records.")
    reviewed = dict(parent, output_root=str(destination))
    summary = {"status": "planned", "source_root": str(source), "source_signature": signature,
               "output_root": str(destination), "participants": [p for p, _ in keys],
               "visit": keys[0][1], "verified_recording_stages": len(keys) * 3,
               "aggregation_policy": AGGREGATION_POLICY, "sleep_wear_policy": SLEEP_WEAR_POLICY,
               "inference_executed": False}
    if not write:
        return summary

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        _aggregate(dict(reviewed, output_root=str(staging)))
        if any(_digest(name) != digest for name, digest in snapshot.items()):
            raise ValueError("Source evidence changed during aggregation; nothing was published.")
        outputs = {str(p.relative_to(staging)): _digest(p)
                   for p in staging.rglob("*") if p.is_file()}
        code = [Path(__file__), *sorted((PROJECT_ROOT / "src").rglob("*.py"))]
        _write(staging / "empatica_aggregation_refresh.json", {
            **summary, "status": "completed", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": snapshot, "outputs": outputs,
            "aggregation_code_sha256": {str(p.relative_to(PROJECT_ROOT)): _digest(p) for p in code},
            "scope": "Exports-only derivative; participant processing outputs stay in the source run.",
            "source_stage_signatures_retained": True,
        })
        # Refuse concurrent publication or an existing directory, even if empty.
        if destination.exists():
            raise FileExistsError("Refresh output was created concurrently.")
        os.rename(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {**summary, "status": "completed", "output_dir": str(destination / "aggregation" / keys[0][1])}


def _optional(stage, description):
    path = description["configurations"].get(stage)
    if path is None:
        raise ValueError(f"No private configuration supplied for {stage}.")
    section = "sleepnet_comparison" if stage == "sleepnet" else "wav2sleep"
    values = _read(path)[section]
    root = Path(description["output_root"])
    source_key = "silver_root" if stage == "sleepnet" else "input_root"
    if _path(values[source_key]) != Path(description["input_root"]) or root not in _path(values["output_root"]).parents:
        raise ValueError("Optional models must use corrected inputs and a destination inside this new analysis run.")
    selected = {r["participant"] for r in description["recordings"]}
    tracker = _read(description["configurations"]["sleep"])["empatica_sleep"].get("recruitment_tracker_path")
    if tracker and values.get("recruitment_tracker_path") != tracker:
        raise ValueError("Optional sleep models must use the same recruitment tracker.")
    if set(values.get("participant_ids", [])) != selected:
        raise ValueError("Optional model participant selection must match the explicit rerun selection.")
    if stage == "sleepnet":
        if values.get("lb_tib_csv_path"):
            raise ValueError("Unverified lower-back clock cannot guide the new comparison.")
        from dare_wearables.wrist.sleep.comparison import ComparisonConfig, create_run, run_comparison, build_reports
        config = ComparisonConfig.from_toml(path)
        pointer = root / "_rerun_status" / "sleepnet_run.json"
        resume = json.loads(pointer.read_text())["run_dir"] if pointer.exists() else None
        run_dir, _ = create_run(config, resume_dir=resume)
        _write(pointer, {"run_dir": str(run_dir)})
        run_comparison(config, run_dir, participants=sorted(selected))
        build_reports(run_dir, min_valid_nights=config.min_valid_nights)
    else:
        from fallspredict_gp_pipeline.wrist.sleep_staging.config import Wav2SleepConfig
        from fallspredict_gp_pipeline.wrist.sleep_staging.pipeline import run_wav2sleep
        config = Wav2SleepConfig.from_toml(path)
        run_dir = config.output_root / "reconstructed_utc_v1"
        # The config already bounds the inventory; selected subjects without an
        # eligible diary night must not prevent other selected subjects running.
        run_wav2sleep(config, run_dir=run_dir)
    return {"status": "finished_check_model_run_status", "output_dir": str(run_dir)}


def run(config_path, stages=CORE_STAGES, participants=None):
    """Execute in dependency order, log failures, and aggregate only finished runs."""
    import pandas as pd
    if not stages or set(stages) - set(STAGES):
        raise ValueError("Choose one or more documented stages.")
    description = plan(config_path)
    selected = {row["participant"] for row in description["recordings"]}
    if participants is not None:
        if not participants or set(participants) - selected or set(stages) & {"aggregate", "sleepnet", "wav2sleep"}:
            raise ValueError("A pilot participant subset is allowed only for core per-recording stages and must be in the configured selection.")
        selected = set(participants)
    root = _prepare(description)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    events, log = [], root / "_rerun_logs" / f"stages_{stamp}.csv"
    for stage in STAGES:
        if stage not in stages:
            continue
        rows = [r for r in description["recordings"] if r["participant"] in selected] if stage in CORE_STAGES[:3] else [{"participant": "selection", "visit": description["recordings"][0]["visit"]}]
        for row in rows:
            item = dict(stage=stage, participant=row["participant"], visit=row["visit"])
            marker = _marker(root, row, stage)
            if stage in CORE_STAGES[:3] and _finished(root, row, stage, description["signature"]):
                events.append({**item, "status": "reused_verified_outputs"})
                log.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(events).to_csv(log, index=False)
                print(stage, row["participant"], "reused_verified_outputs", flush=True)
                continue
            marker.unlink(missing_ok=True)
            try:
                dependencies = ["sleep"] if stage == "hrv" else list(CORE_STAGES[:3]) if stage == "aggregate" else []
                dependency_hashes = {}
                for dependency in dependencies:
                    for record in description["recordings"] if stage == "aggregate" else [row]:
                        if not _finished(root, record, dependency, description["signature"]):
                            raise ValueError(f"{record['participant']}/{record['visit']}: run {dependency} successfully first.")
                        path = _marker(root, record, dependency)
                        dependency_hashes[str(path)] = _digest(path)
                result = _record_stage(stage, row, description) if stage in CORE_STAGES[:3] else _aggregate(description) if stage == "aggregate" else _optional(stage, description)
                if result.get("status") in {"failed", "error"}:
                    raise ValueError(str(result))
                item.update(result)
                _write(marker, {**item, "signature": description["signature"],
                                "outputs": _output_hashes(root, row, stage, description),
                                "dependencies": dependency_hashes})
            except Exception as error:
                item.update(status="failed", reason=f"{type(error).__name__}: {error}")
                error_path = log.parent / f"{stamp}_{row['participant']}_{row['visit']}_{stage}.txt"
                error_path.parent.mkdir(parents=True, exist_ok=True)
                error_path.write_text(traceback.format_exc())
            finally:
                gc.collect()
            events.append(item)
            log.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(events).to_csv(log, index=False)
            print(stage, row["participant"], row["visit"], item.get("status", "finished"), flush=True)
    return pd.DataFrame(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/empatica_dependents.dst.local.toml")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(CORE_STAGES))
    parser.add_argument("--run", action="store_true", help="Execute selected stages; otherwise print a read-only plan.")
    parser.add_argument("--participant", action="append", dest="participants", help="Pilot subset within the configured selection; per-recording stages only.")
    parser.add_argument("--refresh-aggregation-from", help="Verify saved core stages and refresh summaries only; default is a read-only plan.")
    parser.add_argument("--refresh-output-root", help="Fresh, separate exports-only destination for an aggregation refresh.")
    args = parser.parse_args()
    if args.refresh_aggregation_from or args.refresh_output_root:
        if (not args.refresh_aggregation_from or not args.refresh_output_root
                or args.participants or args.stages != list(CORE_STAGES)):
            parser.error("Refresh needs both source/output roots and cannot select stages or participants.")
        print(_json(refresh_aggregation(args.refresh_aggregation_from, args.refresh_output_root, write=args.run)))
        return
    if args.run:
        result = run(args.config, args.stages, participants=args.participants)
        if result.status.eq("failed").any():
            raise SystemExit(1)
    else:
        print(_json(plan(args.config)))


if __name__ == "__main__":
    main()
