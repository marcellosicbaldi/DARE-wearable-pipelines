"""Write verified timestamp/coverage derivatives of a completed UTC run.

No raw decode or scientific analysis is rerun. Original results and completion
manifests remain unchanged. The new directory is a metadata-only derivative,
not a completed pipeline run or a replacement for the parent run plan.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dare_wearables.common.output_state import _digest, signature
from dare_wearables.common.time import TIME_POLICY, utc_index
from dare_wearables.lower_back.posture.lying_functions import tib_observation_coverage


def restore_window_times(windows, respiration, fs):
    """Recover timezone from UTC features at exactly the same sample bounds.

    Never guess the basis of naive window dates. Every start and inclusive end
    must match independent aware UTC respiration anchors at its sample index.
    Other columns and the numeric timestamp values must remain identical.
    """
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("A positive native sample rate is required.")
    result = windows.copy()
    start_keys = ["segment", "start_sample"] if "segment" in windows else ["start_sample"]
    stop_keys = ["segment", "stop_sample"] if "segment" in windows else ["stop_sample"]
    for column, anchor, keys in (("win_start", "start", start_keys), ("win_end", "end", stop_keys)):
        index = respiration.set_index(keys)[anchor]
        if not index.index.is_unique:
            raise ValueError("Respiration sample anchors are not unique.")
        utc_index(index, role="saved respiration acquisition anchors")
        wanted = pd.MultiIndex.from_frame(windows[keys]) if len(keys) > 1 else pd.Index(windows[keys[0]])
        matched = index.reindex(wanted)
        if matched.isna().any():
            raise ValueError("Missing UTC respiration anchor at a GGIR sample boundary.")
        restored = utc_index(matched)
        if column == "win_end":
            restored -= pd.Timedelta(seconds=1/fs)  # GGIR end is inclusive.
        original = pd.DatetimeIndex(windows[column]).as_unit("ns")
        if not np.array_equal(original.asi8, restored.asi8):
            raise ValueError("Saved GGIR timestamp differs from its UTC sample anchor.")
        result[column] = restored
    return result


def observation_grid(folder, quality, summary):
    path = folder/"nonwear/wear_time_quality_1hz.csv"
    if path.exists():
        frame = pd.read_csv(path, usecols=["datetime", "time_valid"], dtype={"time_valid": "boolean"})
        if frame.time_valid.isna().any():
            raise ValueError("Unknown time-valid flags in saved observation grid.")
        index = utc_index(pd.to_datetime(frame.datetime), role="observation grid")
        observed = pd.Series(frame.time_valid.to_numpy(dtype=bool), index=index)
        basis = "saved time_valid flags"
    else:
        invalid = pd.read_csv(folder/"time_quality/time_invalid_intervals.csv")
        if (len(invalid) or quality.get("events") or quality.get("recording_discontinuities")
                or quality["analysis"]["segment_count"] != 1):
            raise ValueError("No saved observation grid for a discontinuous recording.")
        # A complete one-second grid is established by the frozen full-recording
        # QC, not inferred from missing rows. This creates no signal samples.
        first, last = utc_index([summary["start"], summary["last_sample"]])
        index = pd.date_range(first.floor("s"), last.floor("s"), freq="s")
        observed = pd.Series(True, index=index)
        basis = "frozen single-segment QC with no invalid intervals; observation flags only"
    if not observed.index.is_unique or np.any(np.diff(observed.index.asi8) != 1_000_000_000):
        raise ValueError("Observation grid must be complete, unique and one-second UTC.")
    return observed, basis


def reexport(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output == run or run in output.parents or output in run.parents:
        raise ValueError("Choose a separate new derivative directory.")
    if output.exists():
        raise FileExistsError("Choose a new versioned derivative directory.")
    plan_path = run/"run_plan.json"
    plan = json.loads(plan_path.read_text())
    plan_digest = _digest(plan_path)
    if plan_digest != (run/"run_plan.sha256").read_text().strip():
        raise ValueError("Parent run plan changed.")
    bronze = Path(plan["config"]["bronze_root"]).resolve()
    if output == bronze or bronze in output.parents or output in bronze.parents:
        raise ValueError("Derivative outputs must be separate from bronze.")
    state = json.loads((run/"run_status.json").read_text())
    if state["status"] != "completed" or any(r["status"] != "completed" for r in state["recordings"]):
        raise ValueError("All parent recordings must have completed.")
    prepared = []
    # Validate every recording before publishing any corrected data.
    for item in state["recordings"]:
        relative = Path(item["subject"])/item["visit"]/item["sensor"]
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid recording output path.")
        folder = run/"silver"/relative
        marker = folder/"full_run_complete.json"
        complete = json.loads(marker.read_text())
        hashes = {str(p.relative_to(folder)): _digest(p) for p in folder.rglob("*")
                  if p.is_file() and p.name != marker.name}
        if complete["outputs"] != hashes or complete["plan_sha256"] != plan_digest:
            raise ValueError("Parent output hashes or plan identity changed.")
        if complete["input_identity"] != signature({}, [item["source"]]):
            raise ValueError("Parent raw source stat identity changed.")
        quality = json.loads((folder/"time_quality/timestamp_quality.json").read_text())
        summary = json.loads((folder/"nonwear/nonwear_summary.json").read_text())
        if quality.get("time_policy") != TIME_POLICY or quality["clock_resolution"]["configuration"] != plan["clock_configuration"]:
            raise ValueError("Parent acquisition UTC policy is not established.")
        windows = pd.read_parquet(folder/"nonwear/accelerometer_nonwear_windows.parquet")
        respiration = pd.read_parquet(folder/"nonwear/respiration_windows.parquet")
        fixed = restore_window_times(windows, respiration, summary["sample_rate_hz"])
        observed, basis = observation_grid(folder, quality, summary)
        tables = {"nonwear/accelerometer_nonwear_windows.parquet": fixed}
        for name in ("posture/tib_qc_df.csv", "posture/tib_valid_df.csv"):
            original = pd.read_csv(folder/name)
            coverage = tib_observation_coverage(original, observed)
            if any(not np.allclose(original[c], coverage[c], atol=1e-8, rtol=0, equal_nan=True)
                   for c in coverage if c in original):
                raise ValueError("Reconstructed coverage disagrees with saved coverage.")
            changed = original.copy()
            for col in coverage:
                if col not in changed:
                    changed[col] = coverage[col]
            pd.testing.assert_frame_equal(changed[original.columns], original, check_exact=True)
            tables[name] = changed
        prepared.append((relative, tables, dict(subject=item["subject"], visit=item["visit"],
            parent_outputs=hashes, parent_completion_sha256=_digest(marker),
            clock_resolution=quality["clock_resolution"],
            unknown_intervals_source=str(folder/"time_quality/time_invalid_intervals.csv"),
            observation_basis=basis, scientific_columns_unchanged=True,
            timestamp_numeric_values_unchanged=True)))
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for relative, tables, provenance in prepared:
        provenance["outputs"] = {}
        for name, table in tables.items():
            path = output/"corrected_exports"/relative/name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".parquet":
                table.to_parquet(path, index=False)
            else:
                table.to_csv(path, index=False)
            provenance["outputs"][str(path.relative_to(output))] = _digest(path)
        records.append(provenance)
    manifest = dict(schema=1, kind="metadata_only_derivative", parent_run=str(run),
        parent_plan_sha256=plan_digest, created_at_utc=datetime.now(timezone.utc).isoformat(),
        time_policy=TIME_POLICY, clock_configuration=plan["clock_configuration"],
        corrections=["Restore GGIR timezone from aware UTC features at identical sample bounds.",
                     "Add TIB observation coverage; retain all existing scientific columns."],
        no_signal_or_model_reprocessing=True, records=records,
        sources={"script": _digest(__file__), "posture": _digest(Path(sys.modules[tib_observation_coverage.__module__].__file__))})
    (output/"metadata_derivative.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Verified metadata derivatives: {output} ({len(records)} recordings)")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reexport(args.run, args.output)


if __name__ == "__main__":
    main()
