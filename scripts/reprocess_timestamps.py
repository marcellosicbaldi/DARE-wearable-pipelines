#!/usr/bin/env python3
"""Rebuild explicit Empatica selections or validate bounded OMX packet blocks."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    emp = sub.add_parser("empatica")
    emp.add_argument("--bronze-root", type=Path, required=True)
    emp.add_argument("--output-root", type=Path, required=True)
    emp.add_argument("--participants", nargs="+", required=True)
    emp.add_argument("--visits", nargs="+", default=["T0"])
    emp.add_argument("--max-files", type=int, help="Validation only: select at most this many source files.")
    omx = sub.add_parser("omx")
    omx.add_argument("--source", type=Path, required=True)
    omx.add_argument("--output", type=Path, required=True)
    omx.add_argument("--clock-manifest", type=Path, required=True,
                     help="Recording-specific source SHA-256, clock_basis and evidence.")
    omx.add_argument("--packet-start", type=int, default=0)
    omx.add_argument("--packet-limit", type=int, default=2000)
    args = parser.parse_args()
    if args.command == "empatica" and args.max_files is not None and args.max_files <= 0:
        parser.error("--max-files must be positive")
    from dare_wearables.common.time import TIME_POLICY
    if args.command == "empatica":
        from dare_wearables.wrist.data_io.empatica import convert_empatica_avro_files
        output = args.output_root.expanduser()
        # A new root prevents accidental writes into completed study outputs.
        output.mkdir(parents=True, exist_ok=False)
        results = []
        for participant in args.participants:
            for visit in args.visits:
                files = sorted((args.bronze_root.expanduser() / participant / visit
                                / "Empatica/raw_data/v6").glob("*.avro"))
                if args.max_files is not None:
                    files = files[:args.max_files]
                identity = {"participant": participant, "visit": visit}
                try:
                    result = convert_empatica_avro_files(
                        files, output / participant / visit / "Empatica")
                    results.append({**identity, **result,
                                    "validation_subset": args.max_files is not None})
                except Exception as error:
                    results.append({**identity, "status": "failed", "error": str(error)})
                print(participant, visit, results[-1]["status"], flush=True)
        (output / "reprocessing.json").write_text(json.dumps(
            {"time_policy": TIME_POLICY, "results": results}, indent=2, default=str) + "\n")
        if any(result["status"] == "failed" for result in results):
            raise SystemExit(1)
    else:
        from dare_wearables.common.output_state import _digest
        from dare_wearables.lower_back.io.mcroberts_loader import read_dp7_as_dataframe_fast
        from dare_wearables.lower_back.io.timestamp_quality import TimestampOptions
        manifest = json.loads(args.clock_manifest.read_text())
        if manifest["source_sha256"] != _digest(args.source):
            raise ValueError("Clock evidence belongs to a different source file.")
        options = TimestampOptions.from_mapping(manifest["timestamps"])
        frame = read_dp7_as_dataframe_fast(
            args.source, timestamps=options, packet_start=args.packet_start,
            packet_limit=args.packet_limit, verbose=0)
        args.output.mkdir(parents=True, exist_ok=False)
        frame.to_parquet(args.output / "observations.parquet")
        (args.output / "provenance.json").write_text(json.dumps({
            "time_policy": TIME_POLICY, "clock_manifest": manifest,
            "timestamp_quality": frame.attrs["timestamp_quality"],
            "scope": "bounded packet validation; not a full recording or gait/nonwear rerun",
        }, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
