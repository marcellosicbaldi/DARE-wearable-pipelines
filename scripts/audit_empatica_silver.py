#!/usr/bin/env python3
"""Stream a representative silver audit, including raw waveform offset checks."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from avro.datafile import DataFileReader
from avro.io import DatumReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dare_wearables.wrist.data_io.read_avro_mod import ReadEmpaticaAvro


def match_waveform(frame, target_ns, reference, *, tolerance_ns=100_000_000):
    """Require both waveform agreement and proximity to the candidate instant.

    A gap must not let searchsorted's next observation become an offset match.
    Source order is retained even when a batch contains a clock anomaly.
    """
    if frame.index.is_monotonic_increasing:
        position=frame.index.searchsorted(pd.Timestamp(target_ns, tz=frame.index.tz))
        locations=range(max(0,position-3),min(len(frame),position+4))
    else:
        locations=np.flatnonzero(np.abs(frame.index.asi8-target_ns)<=tolerance_ns)
    best=None
    for location in locations:
        if abs(frame.index[location].value-target_ns)>tolerance_ns:
            continue
        observed=frame.iloc[location:location+len(reference)][["x","y","z"]].to_numpy()
        if len(observed)!=len(reference):
            continue
        error=float(np.max(np.abs(observed-reference)))
        if best is None or error<best[0]:
            best=(error,location)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bronze-root", type=Path, required=True)
    parser.add_argument("--silver-root", type=Path, required=True)
    parser.add_argument("--participants", nargs="+", required=True)
    parser.add_argument("--visit", default="T0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for participant in args.participants:
        files = sorted((args.bronze_root / participant / args.visit / "Empatica/raw_data/v6").glob("*.avro"))
        candidates = []
        if files:
            epochs = np.array([int(p.stem.rsplit("_", 1)[-1]) for p in files])
            first, last = pd.to_datetime([epochs.min(), epochs.max()], unit="s", utc=True)
            grid = pd.date_range(first.floor("D"), last.ceil("D"), freq="1h")
            offsets = np.array([x.tz_convert("Europe/Rome").utcoffset().total_seconds() for x in grid])
            transitions = grid[np.flatnonzero(np.diff(offsets)) + 1]
            chosen = {0, len(files)-1}
            for transition in transitions:
                for delta in (-600, 600):
                    position = int(np.searchsorted(epochs, transition.timestamp()))
                    chosen.add(max(0, min(len(files)-1, position-1 if delta < 0 else position)))
            for file_index in sorted(chosen):
                source = files[file_index]
                with source.open("rb") as f, DataFileReader(f, DatumReader()) as reader:
                    record = next(reader)
                try:
                    raw = ReadEmpaticaAvro(resample_to_bvp=True).get_datastreams(record["rawData"])
                    reference = raw["acc"][:128]
                    utc = pd.Timestamp(raw["time"][0], unit="s", tz="UTC")
                    wall = utc.tz_convert("Europe/Rome").tz_localize(None)
                    for shift in (-7200, -3600, 0, 3600, 7200):
                        candidates.append({"source": source.name, "raw_utc": utc.isoformat(),
                                           "correct_rome_wall": str(wall),
                                           "file_timezone": record["timezone"],
                                           "candidate_shift_seconds": shift,
                                           "target_ns": (wall+pd.Timedelta(seconds=shift)).value,
                                           "reference": reference, "matched": False})
                except ValueError:
                    pass
        streams = {}
        for name in ("acc", "ppg", "temp"):
            path = args.silver_root / participant / args.visit / "Empatica" / f"{name}.parquet"
            if not path.exists():
                continue
            pf = pq.ParquetFile(path)
            metadata = json.loads(pf.schema_arrow.metadata[b"pandas"])
            index_col = metadata["index_columns"][0]
            data_cols = [c for c in pf.schema_arrow.names if c != index_col]
            counts = dict(rows=0, identical_duplicate_groups=0, identical_rows_collapsible=0,
                          conflicting_duplicate_groups=0, conflicting_rows=0,
                          backward_intervals=0, duplicate_examples=[])
            carry = None
            for batch in pf.iter_batches(batch_size=262144, columns=[index_col, *data_cols]):
                df = batch.to_pandas()
                if index_col in df:
                    df.index = pd.DatetimeIndex(df.pop(index_col))
                counts["rows"] += len(df)
                if carry is not None:
                    df = pd.concat([carry, df])
                if name == "acc":
                    for candidate in candidates:
                        if candidate["matched"] or not len(df):
                            continue
                        target = candidate["target_ns"]
                        if df.index.tz is not None:
                            target=pd.Timestamp(candidate["raw_utc"]).value+int(candidate["candidate_shift_seconds"]*1e9)
                        if not df.index.min().value <= target <= df.index.max().value:
                            continue
                        best=match_waveform(df,target,candidate["reference"])
                        if best:
                            candidate["best_max_abs_error"] = best[0]
                            candidate["silver_start"] = str(df.index[best[1]])
                            candidate["matched"] = best[0] < 1e-7
                            candidate["timestamp_delta_ns"] = int(df.index[best[1]].value-target)
                            candidate["comparison_basis"] = "aware UTC acquisition" if df.index.tz else "naive legacy Rome wall labels"
                # Defer the last timestamp group to retain duplicates crossing batches.
                carry = df.loc[df.index == df.index[-1]].copy()
                work = df.iloc[:len(df)-len(carry)]
                counts["backward_intervals"] += int(np.count_nonzero(np.diff(df.index.asi8) < 0))
                dup = work.loc[work.index.duplicated(keep=False)]
                for timestamp, group in dup.groupby(level=0, sort=False):
                    same = len(group.drop_duplicates()) == 1
                    if same:
                        counts["identical_duplicate_groups"] += 1
                        counts["identical_rows_collapsible"] += len(group)-1
                    else:
                        counts["conflicting_duplicate_groups"] += 1
                        counts["conflicting_rows"] += len(group)
                    if len(counts["duplicate_examples"]) < 20:
                        counts["duplicate_examples"].append({
                            "timestamp": str(timestamp), "count": len(group),
                            "kind": "identical" if same else "conflicting"})
            if carry is not None and len(carry) > 1:
                same = len(carry.drop_duplicates()) == 1
                counts["identical_duplicate_groups" if same else "conflicting_duplicate_groups"] += 1
                counts["identical_rows_collapsible" if same else "conflicting_rows"] += len(carry)-1 if same else len(carry)
            streams[name] = counts
            print(participant, name, counts["rows"], "rows audited", flush=True)
        serializable = [{k: value for k, value in candidate.items() if k != "reference"}
                        for candidate in candidates]
        result = {"participant": participant, "streams": streams, "waveform_candidates": serializable,
                  "scope": "Full selected silver stream scan; bounded first/last and transition raw waveform matching."}
        results.append(result)
        (args.output / f"{participant}.json").write_text(json.dumps(result, indent=2))
    (args.output / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
