"""Convert raw EmbracePlus AVRO recordings into the wrist silver input tables."""
from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from avro.datafile import DataFileReader
from avro.io import DatumReader

from .read_avro_mod import ReadEmpaticaAvro


def convert_empatica_avro_files(
    avro_files: Iterable[str | Path], output_dir: str | Path, *,
    min_duration_seconds: float = 4.0, parquet_engine: str = "fastparquet",
    overwrite: bool = False,
) -> dict:
    """Reconstruct native UTC streams from per-stream AVRO acquisition anchors.

    File timezone fields are audited, never added to acquisition timestamps.
    Streams retain their native cadence and values; alignment belongs downstream.
    Identical duplicate observations collapse with provenance. Conflicting
    candidates are excluded as unknown support, never averaged or interpolated.
    A legacy output directory cannot be overwritten by this timestamp policy.
    """
    from dare_wearables.common.time import (
        TIME_POLICY, LOCAL_ZONE, acquisition_index, resolve_duplicates, exclude_phase_overlaps,
    )
    from dare_wearables.common.output_state import signature, _digest
    if not np.isfinite(min_duration_seconds) or min_duration_seconds < 0:
        raise ValueError("min_duration_seconds must be finite and non-negative.")
    files = sorted(Path(path).expanduser().resolve() for path in avro_files)
    if not files:
        raise FileNotFoundError("No EmbracePlus AVRO files were supplied.")
    if len(set(files)) != len(files):
        raise ValueError("The AVRO file list contains duplicate paths.")
    destination = Path(output_dir).expanduser().resolve()
    paths = {name: destination / f"{name}.parquet" for name in ("acc", "ppg", "temp")}
    report_name = "empatica_conversion.json"
    report = destination / report_name
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        previous = json.loads(report.read_text()) if report.exists() else {}
        if previous.get("time_policy") != TIME_POLICY:
            raise FileExistsError("Legacy outputs are immutable: choose a new versioned silver root.")
        if not overwrite:
            raise FileExistsError("Existing UTC outputs require overwrite=True or a new versioned root.")
    input_signature = signature({"time_policy": TIME_POLICY, "min_duration_seconds": min_duration_seconds}, files)
    chunks = {name: [] for name in paths}
    ledger, skipped, identities = [], [], []
    processed = 0
    for path in files:
        stat = path.stat()
        identities.append({"path": str(path), "size_bytes": stat.st_size,
                           "mtime_ns": stat.st_mtime_ns, "sha256": _digest(path)})
        record_number = 0
        with path.open("rb") as source, DataFileReader(source, DatumReader()) as reader:
            for record_number, record in enumerate(reader, start=1):
                retained = False
                for name, raw_name, columns in (("acc", "accelerometer", ["x", "y", "z"]),
                                                  ("ppg", "bvp", ["ppg"]),
                                                  ("temp", "temperature", ["temp"])):
                    raw = record["rawData"].get(raw_name, {})
                    count = len(raw.get("x", []) if name == "acc" else raw.get("values", []))
                    fs = float(raw.get("samplingFrequency", 0))
                    if not np.isfinite(fs) or fs <= 0 or count == 0 or count / fs < min_duration_seconds:
                        skipped.append({"file": path.name, "record": record_number, "stream": name,
                                        "reason": "empty, invalid frequency or too short"})
                        continue
                    decoded = ReadEmpaticaAvro._sampled_stream(raw, axes=name == "acc")
                    index = acquisition_index(raw["timestampStart"], fs, count)
                    frame = pd.DataFrame(decoded["values"], index=index, columns=columns)
                    if not np.isfinite(frame.to_numpy()).all():
                        raise ValueError(f"{path.name}: non-finite {name} samples.")
                    chunks[name].append(frame)
                    offsets = sorted({int(index[0].tz_convert(LOCAL_ZONE).utcoffset().total_seconds()),
                                      int(index[-1].tz_convert(LOCAL_ZONE).utcoffset().total_seconds())})
                    ledger.append({"file": str(path), "record": record_number, "stream": name,
                                   "timestamp_start_us": int(raw["timestampStart"]), "native_frequency": fs,
                                   "count": count, "start": index[0].isoformat(), "last": index[-1].isoformat(),
                                   "file_timezone_seconds": record.get("timezone"),
                                   "rome_offsets_seconds": offsets,
                                   "file_offset_disagrees": record.get("timezone") not in offsets})
                    retained = True
                processed += int(retained)
        if record_number == 0:
            skipped.append({"file": path.name, "record": 0, "reason": "empty AVRO container"})
    summary = {"time_policy": TIME_POLICY, "input_signature": input_signature,
               "files_found": len(files), "records_processed": processed,
               "records_skipped": len(skipped), "skipped_records": skipped,
               "sources": identities, "acquisition_anchors": ledger,
               "timestamp_basis": "per-stream timestampStart UTC microseconds + native samplingFrequency",
               "file_timezone_applied": False, "timestamp_convention": "aware_UTC",
               "acceleration_units": "g", "acceleration_alignment": "native_unresampled"}
    if not processed:
        return {**summary, "status": "skipped", "reason": "No valid stream records"}
    if any(not chunks[name] for name in paths):
        raise ValueError("ACC, PPG and temperature each need observed samples for the silver output set.")
    tables, duplicates, unknown = {}, {}, []
    for name in paths:
        stream_ledger = [entry for entry in ledger if entry["stream"] == name]
        fs = max(entry["native_frequency"] for entry in stream_ledger)
        stream_chunks, overlaps = exclude_phase_overlaps(chunks[name], stream_ledger)
        tables[name], duplicates[name] = resolve_duplicates(
            pd.concat(stream_chunks, copy=False), frequency=fs, source_ledger=stream_ledger)
        duplicates[name]["overlapping_grid_intervals"] = overlaps
        unknown.extend({**interval, "stream": name} for interval in overlaps)
        unknown.extend({**interval, "stream": name} for interval in duplicates[name]["unknown_intervals"])
    summary.update({"status": "completed", "duplicate_audit": duplicates,
                    "sample_counts": {name: len(frame) for name, frame in tables.items()}})
    if input_signature != signature({"time_policy": TIME_POLICY, "min_duration_seconds": min_duration_seconds}, files):
        raise ValueError("Source files changed during conversion.")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".empatica-", dir=destination) as staging:
        stage = Path(staging)
        for name, table in tables.items():
            table.to_parquet(stage / paths[name].name, engine=parquet_engine)
        pd.DataFrame(unknown, columns=["stream", "start", "end", "reason", "candidate_count", "sources"]).to_csv(
            stage / "time_invalid_intervals.csv", index=False)
        (stage / report_name).write_text(json.dumps(summary, indent=2, default=str) + "\n")
        for path in paths.values():
            (stage / path.name).replace(path)
        (stage / "time_invalid_intervals.csv").replace(destination / "time_invalid_intervals.csv")
        (stage / report_name).replace(report)
    return {**summary, "output_paths": paths, "report_path": report}


def convert_empatica_recording(
    bronze_root: str | Path,
    silver_root: str | Path,
    *,
    participant: str,
    visit: str = "T0",
    sensor: str = "Empatica",
    raw_subdir: str | Path = "raw_data/v6",
    min_duration_seconds: float = 4.0,
    parquet_engine: str = "fastparquet",
    overwrite: bool = False,
) -> dict:
    """Convert bronze/<participant>/<visit>/<sensor>/raw_data/v6/*.avro."""
    relative = Path(str(participant)) / str(visit) / str(sensor)
    source = Path(bronze_root).expanduser() / relative / raw_subdir
    files = sorted(source.glob("*.avro"))
    identity = {"participant": str(participant), "visit": str(visit), "sensor": str(sensor)}
    if not files:
        return {**identity, "status": "skipped", "reason": "No AVRO files", "input_dir": source}
    return {
        **identity,
        **convert_empatica_avro_files(
            files, Path(silver_root).expanduser() / relative,
            min_duration_seconds=min_duration_seconds,
            parquet_engine=parquet_engine, overwrite=overwrite,
        ),
    }


def convert_empatica_dataset(
    bronze_root: str | Path,
    silver_root: str | Path,
    *,
    participant_ids: Iterable[str] | None = None,
    visits: Iterable[str] = ("T0",),
    sensor: str = "Empatica",
    raw_subdir: str | Path = "raw_data/v6",
    min_duration_seconds: float = 4.0,
    parquet_engine: str = "fastparquet",
    overwrite: bool = False,
) -> list[dict]:
    """Convert selected participants/visits and return a per-recording inventory.

    participant_ids=None discovers non-hidden participant directories. Existing
    complete output sets are skipped unless overwrite=True; partial sets fail.
    Other recording failures are reported so the remaining batch can continue.
    """
    root = Path(bronze_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Bronze root not found: {root}")
    participants = (sorted(path.name for path in root.iterdir()
                           if path.is_dir() and not path.name.startswith("."))
                    if participant_ids is None else list(participant_ids))
    visit_ids = list(visits)
    results = []
    for participant in participants:
        for visit in visit_ids:
            identity = {"participant": str(participant), "visit": str(visit), "sensor": sensor}
            output = Path(silver_root).expanduser() / str(participant) / str(visit) / sensor
            if not overwrite and all((output / f"{name}.parquet").is_file()
                                     for name in ("acc", "ppg", "temp")):
                from dare_wearables.common.time import TIME_POLICY
                from dare_wearables.common.output_state import signature
                marker = output / "empatica_conversion.json"
                previous = json.loads(marker.read_text()) if marker.exists() else {}
                files = sorted((root / str(participant) / str(visit) / sensor / raw_subdir).glob("*.avro"))
                current = signature({"time_policy": TIME_POLICY, "min_duration_seconds": min_duration_seconds}, files)
                if previous.get("time_policy") == TIME_POLICY and previous.get("input_signature") == current:
                    results.append({**identity, "status": "skipped", "reason": "Verified UTC Parquets already exist"})
                    continue
            try:
                results.append(convert_empatica_recording(
                    root, silver_root, participant=str(participant), visit=str(visit),
                    sensor=sensor, raw_subdir=raw_subdir,
                    min_duration_seconds=min_duration_seconds,
                    parquet_engine=parquet_engine, overwrite=overwrite,
                ))
            except Exception as error:
                results.append({**identity, "status": "failed",
                                "reason": f"{type(error).__name__}: {error}"})
    return results
