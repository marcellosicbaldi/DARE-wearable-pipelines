#!/usr/bin/env python3
"""Read-only setup-offset inventory for an explicit list of OMX recordings.

Writes a new versioned manifest suitable for lower_back.timestamps.setup_manifest.
No signals, calibration, nonwear, gait, sleep or inference are processed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dare_wearables.common.output_state import _digest
from dare_wearables.lower_back.io.clock import CLOCK_POLICY, resolve_recording_clock
from dare_wearables.lower_back.io.timestamp_quality import TimestampOptions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--setup-manifest", type=Path)
    parser.add_argument("--require-setup", action="store_true", help="Disable recording-start proxies.")
    parser.add_argument("--hash-sources", action="store_true", help="Also read full files for SHA-256 bindings.")
    args = parser.parse_args()
    sources = [p.expanduser().resolve() for p in args.sources]
    if len(set(sources)) != len(sources):
        parser.error("Duplicate source paths.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    options = TimestampOptions(setup_manifest=str(args.setup_manifest.resolve()) if args.setup_manifest else None,
                               allow_recording_start_proxy=not args.require_setup)
    records, failures = [], []
    for source in sources:
        try:
            resolved, provenance = resolve_recording_clock(source, options)
            row = {**provenance["source_identity"], "setup_time": provenance["setup_time_input"],
                   "setup_source": provenance["setup_source"], "utc_offset_minutes": resolved.utc_offset_minutes,
                   "basis_status": provenance["basis_status"], "clock_resolution": provenance}
            if args.hash_sources:
                row["source_sha256"] = _digest(source)
                if source.stat().st_size != row["size_bytes"] or source.stat().st_mtime_ns != row["mtime_ns"]:
                    raise ValueError("Source changed during hashing.")
            records.append(row)
            print(f"{source.name}: UTC+{resolved.utc_offset_minutes/60:g}; {provenance['setup_source']}", flush=True)
        except (OSError, ValueError, KeyError) as error:
            failures.append({"source": str(source), "error": str(error)})
            print(f"{source.name}: unresolved: {error}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "setup_manifest.json").write_text(json.dumps({
        "schema": 1, "clock_policy": CLOCK_POLICY, "recordings": records}, indent=2) + "\n")
    (args.output / "audit.json").write_text(json.dumps({
        "status": "completed_with_failures" if failures else "completed", "failures": failures,
        "requested_recordings": len(sources), "resolved_recordings": len(records),
        "signals_processed": False, "source_files_written": False,
        "recording_packet_quality_validated": False,
        "scope": "Setup-offset selection only; later bad anchors, clock resets and gaps require independent packet QC."}, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
