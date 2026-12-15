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


def _skip_reason(record: dict, min_duration_seconds: float) -> str | None:
    raw = record["rawData"]
    for name, field in (("accelerometer", "x"), ("bvp", "values")):
        stream = raw.get(name, {})
        count = len(stream.get(field, []))
        frequency = float(stream.get("samplingFrequency", 0))
        if not np.isfinite(frequency) or frequency <= 0:
            return f"{name}: non-positive or invalid sampling frequency"
        if not count:
            return f"{name}: empty stream"
        if count / frequency < min_duration_seconds:
            return f"{name}: shorter than {min_duration_seconds:g} seconds"
    return None


def _frame(values: list[np.ndarray], times: list[np.ndarray], columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(np.concatenate(values), columns=columns,
                         index=pd.to_datetime(np.concatenate(times), unit="s")).sort_index()
    if frame.index.hasnans:
        raise ValueError(f"{columns}: invalid AVRO timestamps.")
    if frame.index.has_duplicates:
        raise ValueError(
            f"{columns}: duplicate timestamps after AVRO concatenation; "
            "review overlapping files or local-time DST folds before conversion."
        )
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{columns}: non-finite AVRO samples.")
    return frame


def convert_empatica_avro_files(
    avro_files: Iterable[str | Path],
    output_dir: str | Path,
    *,
    min_duration_seconds: float = 4.0,
    parquet_engine: str = "fastparquet",
    overwrite: bool = False,
) -> dict:
    """Concatenate all valid records into acc, ppg and temp Parquet files.

    ACC is scaled to g and aligned to the BVP/PPG time grid independently in
    each record. Temperature retains its original sampling frequency. Each
    record's timezone offset is added before producing naive local datetimes,
    preserving the supplied process_empatica notebook's silver convention.
    No data are filled across AVRO files or recording gaps.

    Empty/zero-frequency/short ACC or BVP records are reported and skipped.
    Malformed data, duplicate timestamps, or missing temperature across the
    entire recording fail before outputs are written. Existing files require
    explicit overwrite=True. All tables are staged before replacing outputs.
    """
    if not np.isfinite(min_duration_seconds) or min_duration_seconds < 0:
        raise ValueError("min_duration_seconds must be finite and non-negative.")
    files = sorted(Path(path).expanduser().resolve() for path in avro_files)
    if not files:
        raise FileNotFoundError("No EmbracePlus AVRO files were supplied.")
    if len(set(files)) != len(files):
        raise ValueError("The AVRO file list contains duplicate paths.")
    destination = Path(output_dir).expanduser().resolve()
    paths = {name: destination / f"{name}.parquet" for name in ("acc", "ppg", "temp")}
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Existing Empatica Parquet files; pass overwrite=True: {existing}")

    values = {name: [] for name in paths}
    times = {name: [] for name in paths}
    skipped = []
    processed = 0
    decoder = ReadEmpaticaAvro()
    for path in files:
        record_number = 0
        with path.open("rb") as source, DataFileReader(source, DatumReader()) as reader:
            for record_number, record in enumerate(reader, start=1):
                reason = _skip_reason(record, min_duration_seconds)
                if reason is not None:
                    skipped.append({"file": path.name, "record": record_number, "reason": reason})
                    continue
                try:
                    streams = decoder.read_record(record)
                except (KeyError, ValueError, IndexError) as error:
                    raise ValueError(f"Cannot decode {path.name}, record {record_number}: {error}") from error
                if len(streams["acc"]) != len(streams["time"]) or not len(streams["time"]):
                    raise ValueError(f"No aligned ACC/PPG samples in {path.name}, record {record_number}.")
                values["acc"].append(streams["acc"])
                values["ppg"].append(streams["bvp"])
                times["acc"].append(streams["time"])
                times["ppg"].append(streams["time"])
                if len(streams["temp"]):
                    values["temp"].append(streams["temp"])
                    times["temp"].append(streams["time_temp"])
                processed += 1
        if record_number == 0:
            skipped.append({"file": path.name, "record": 0, "reason": "empty AVRO container"})

    summary = {
        "files_found": len(files), "records_processed": processed,
        "records_skipped": len(skipped), "skipped_records": skipped,
    }
    if processed == 0:
        return {"status": "skipped", "reason": "No valid ACC/PPG records", **summary}
    if not values["temp"]:
        raise ValueError("No temperature samples found; wrist sleep requires temp.parquet.")
    tables = {
        name: _frame(values[name], times[name], columns)
        for name, columns in (("acc", ["x", "y", "z"]), ("ppg", ["ppg"]), ("temp", ["temp"]))
    }
    summary.update({
        "status": "completed", "sample_counts": {name: len(frame) for name, frame in tables.items()},
        "timestamp_convention": "naive_local_from_record_timezone_offset",
        "acceleration_units": "g", "acceleration_alignment": "BVP/PPG",
    })
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".empatica-", dir=destination) as staging:
        stage = Path(staging)
        for name, table in tables.items():
            table.to_parquet(stage / paths[name].name, engine=parquet_engine)
        report_name = "empatica_conversion.json"
        (stage / report_name).write_text(json.dumps(summary, indent=2) + "\n")
        for path in paths.values():
            (stage / path.name).replace(path)
        (stage / report_name).replace(destination / report_name)
    return {**summary, "output_paths": paths, "report_path": destination / report_name}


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
                results.append({**identity, "status": "skipped", "reason": "Parquet files already exist"})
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
