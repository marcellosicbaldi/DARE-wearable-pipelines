#!/usr/bin/env python3
"""Small, frozen-subject pilot comparing historical IBIs and ACC+SQA windows.

The selection JSON supplies participant, legacy_day and a saved selected-night
row. No cohort extraction or nearest-time window matching is performed.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dare_wearables.common.recording import in_timezone, timestamp_in_timezone
from dare_wearables.wrist.heart_rate_variability.config import HRVConfig
from dare_wearables.wrist.heart_rate_variability import paper, pipeline
from dare_wearables.wrist.heart_rate_variability.sqa import load_sqa


METRICS = ("rmssd", "mean_hr", "sdnn", "PIP")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_windows(frame, zone):
    frame = frame.copy()
    for column in ("window_start", "window_end", "time"):
        if column not in frame:
            continue
        frame[column] = pd.DatetimeIndex([timestamp_in_timezone(t, zone) for t in frame[column]])
    return frame


def read_signal_range(path, start, end, zone, *, include_end=False, allow_legacy_clock=False):
    """Predicate-filter the source file, preserving its native sample index."""
    parquet = pq.ParquetFile(path)
    metadata = json.loads(parquet.schema_arrow.metadata[b"pandas"])
    index_column = next(c for c in metadata["index_columns"] if isinstance(c, str))
    index_type = parquet.schema_arrow.field(index_column).type
    if index_type.tz is None:
        left, right = start.tz_convert(zone).tz_localize(None), end.tz_convert(zone).tz_localize(None)
    else:
        left, right = start.tz_convert(index_type.tz), end.tz_convert(index_type.tz)
    table = pq.read_table(path, filters=[(index_column, ">=", left), (index_column, "<=" if include_end else "<", right)])
    frame = table.to_pandas()
    if frame.index.tz is None and allow_legacy_clock:
        # Explicit retrospective interpretation, never a corrected signal export.
        frame.index = frame.index.tz_localize(zone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
        frame.attrs["time_basis"] = "legacy wall-clock interpretation; unverified acquisition timing"
    else:
        frame = in_timezone(frame, zone)
    frame = frame.sort_index()
    if not frame.empty and (frame.index[0] < start or frame.index[-1] > end
                            or (not include_end and frame.index[-1] == end)):
        raise AssertionError("Parquet range read exceeded selected night bounds")
    return frame


def legacy_ibi(path, start, end, zone):
    # Crop before localizing: unrelated nights can straddle a DST clock fold.
    frame = read_signal_range(path, start, end, zone, include_end=True, allow_legacy_clock=True)
    column = next((name for name in ("ibi", "0", 0) if name in frame), None)
    if column is None:
        raise ValueError("Unrecognized historical IBI schema")
    values = frame.loc[(frame.index >= start) & (frame.index <= end), column]
    if values.index.has_duplicates or not values.index.is_monotonic_increasing:
        raise ValueError("Historical IBI timestamps are not unique and ordered")
    return values


def quiet_supports(windows):
    """Union overlapping accepted legacy windows; never fill an uncovered gap."""
    supports = []
    for row in windows.sort_values("window_start").itertuples(index=False):
        if supports and row.window_start <= supports[-1][1]:
            supports[-1][1] = max(supports[-1][1], row.window_end)
        else:
            supports.append([row.window_start, row.window_end])
    return supports


def validate_saved_metrics(windows, values):
    errors = {metric: [] for metric in METRICS}
    for row in windows.itertuples(index=False):
        local = values.loc[row.window_start:row.window_end].dropna()
        metrics = paper.interval_metrics(local.to_numpy())
        if len(local) != int(row.n_beats):
            raise AssertionError("Historical IBI count differs from saved native window")
        for metric in METRICS:
            expected = getattr(row, metric)
            actual = metrics[metric]
            if not np.isclose(actual, expected, rtol=1e-9, atol=1e-7, equal_nan=True):
                raise AssertionError(f"Historical {metric} does not reproduce from saved IBIs")
            if np.isfinite(expected):
                errors[metric].append(abs(actual - expected))
    return {metric: max(errors[metric], default=0.) for metric in METRICS}


def compare_same_windows(candidates, previous_windows, values):
    """Evaluate historical cleaned IBIs at the new grid's identical boundaries."""
    supports = quiet_supports(previous_windows)
    native = set(zip(previous_windows.window_start, previous_windows.window_end))
    rows = []
    for row in candidates.itertuples(index=False):
        supported = any(left <= row.window_start and right >= row.window_end for left, right in supports)
        local = values.loc[row.window_start:row.window_end]
        metrics = paper.interval_metrics(local.to_numpy()) if supported else dict.fromkeys(METRICS, np.nan)
        valid = supported and all(np.isfinite(list(metrics.values())))
        result = row._asdict()
        for metric in METRICS:
            result[f"new_{metric}"] = result.pop(metric)
            result[f"old_{metric}"] = metrics[metric]
            result[f"delta_{metric}"] = result[f"new_{metric}"] - metrics[metric]
        result.update(old_support_complete=supported, old_metrics_valid=valid, old_n_intervals=len(local),
                      old_native_exact_match=(row.window_start, row.window_end) in native)
        result["paired"] = valid and bool(row.metrics_valid)
        rows.append(result)
    return pd.DataFrame(rows)


def summarize(comparison, original, participant):
    summary = {"participant": participant, "old_native_windows": len(original),
               "old_native_five_minute_windows": int(original.window_length_s.eq(300).sum()),
               "old_native_short_windows": int(original.window_length_s.lt(300).sum()),
               "new_candidates": len(comparison), "new_retained": int(comparison.retained.sum()),
               "paired_candidates": int(comparison.paired.sum()),
               "paired_retained": int((comparison.paired & comparison.retained).sum()),
               "exact_native_boundary_matches": int(comparison.old_native_exact_match.sum())}
    for label, mask in (("all_paired", comparison.paired),
                        ("retained_paired", comparison.paired & comparison.retained)):
        local = comparison.loc[mask]
        for metric in METRICS:
            delta = local[f"delta_{metric}"]
            summary[f"{label}_{metric}_median_delta"] = delta.median()
            summary[f"{label}_{metric}_mean_absolute_delta"] = delta.abs().mean()
            summary[f"{label}_{metric}_p95_absolute_delta"] = delta.abs().quantile(.95)
            summary[f"{label}_{metric}_max_absolute_delta"] = delta.abs().max()
    paired = comparison.loc[comparison.paired]
    kept = paired.loc[paired.retained]
    for metric in METRICS:
        summary[f"old_native_{metric}_median"] = original[metric].median()
        summary[f"old_common_grid_all_{metric}_median"] = paired[f"old_{metric}"].median()
        summary[f"old_common_grid_retained_{metric}_median"] = kept[f"old_{metric}"].median()
        summary[f"new_common_grid_retained_{metric}_median"] = kept[f"new_{metric}"].median()
        summary[f"old_common_grid_all_{metric}_mean"] = paired[f"old_{metric}"].mean()
        summary[f"old_common_grid_retained_{metric}_mean"] = kept[f"old_{metric}"].mean()
        summary[f"new_common_grid_retained_{metric}_mean"] = kept[f"new_{metric}"].mean()
    return summary


def plot_comparison(combined, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subjects = combined.participant.unique()
    fig, axes = plt.subplots(len(subjects), 2, figsize=(15, 3.6*len(subjects)), squeeze=False)
    for r, subject in enumerate(subjects):
        local = combined.loc[combined.participant.eq(subject) & combined.paired].sort_values("window_start")
        hours = (local.time - local.spt_start) / pd.Timedelta(hours=1)
        for c, (metric, label) in enumerate((("rmssd", "RMSSD (ms)"), ("mean_hr", "Mean HR (bpm)"))):
            ax = axes[r, c]
            ax.plot(hours, local[f"old_{metric}"], ".", ms=3.5, color="#505966", label="Previous IBIs, same 5-min window")
            kept = local.retained
            ax.scatter(hours.loc[kept], local.loc[kept, f"new_{metric}"], s=12, color="#087e8b", label="New pipeline: retained", zorder=3)
            ax.scatter(hours.loc[~kept], local.loc[~kept, f"new_{metric}"], s=14, marker="x", color="#cf6438", label="New pipeline: rejected", zorder=2)
            ax.set(title=f"Subject {subject}", ylabel=label, xlabel="Hours from selected SPT start")
            ax.grid(alpha=.18)
            if r == 0 and c == 0:
                ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Window-by-window HRV pilot · identical five-minute boundaries", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(folder/"window_comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--new-silver-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    if not 1 <= len(selection["selected"]) <= 5:
        raise ValueError("This comparison is limited to one through five selected subjects")
    config = HRVConfig.from_toml(args.config)
    if config.method != paper.METHOD:
        raise ValueError("The comparison configuration must select acc_sqa_5min")
    output = args.report_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "selection": selection,
                "script_sha256": digest(__file__), "python": platform.python_version(),
                "new_silver_root": str(args.new_silver_root.resolve()),
                "comparison": "historical saved cleaned IBIs rewindowed on identical new five-minute boundaries; no nearest-window matching",
                "overrides": "one saved legacy selected night per subject; range-filtered native raw source reads; no source changes",
                "subjects": []}
    model = load_sqa(args.model_cache)
    summaries, combined = [], []
    for spec in selection["selected"]:
        participant = str(spec["participant"])
        print(f"Starting subject {participant}, legacy night {spec['legacy_day']}", flush=True)
        old_path = Path(spec["legacy_hrv_path"])
        old_ibi_path = old_path.parent/"ibi_quiet.parquet"
        selected_path = old_path.parent/"hrv_sleep_windows_selected.csv"
        before = {str(path): digest(path) for path in (old_path, old_ibi_path, selected_path)}
        old = pd.read_csv(old_path)
        old = parse_windows(old.loc[old.day.eq(spec["legacy_day"])], config.timezone)
        night = pd.DataFrame([spec["night"]])
        start = timestamp_in_timezone(night.spt_start.iloc[0], config.timezone)
        end = timestamp_in_timezone(night.spt_end.iloc[0], config.timezone)
        if start.month in selection.get("excluded_months", []) or end.month in selection.get("excluded_months", []):
            raise ValueError("Selected night violates the frozen excluded-month constraint")
        historical = legacy_ibi(old_ibi_path, start, end, config.timezone)
        parity = validate_saved_metrics(old, historical)
        config.output_root = args.new_silver_root.resolve()
        config.sqa_cache_dir = args.model_cache.resolve()
        config.participant = participant
        with ExitStack() as stack:
            stack.enter_context(patch.object(pipeline, "_load_selected_sleep_windows", return_value=(night, selected_path, "pilot_saved_legacy_bounds")))
            stack.enter_context(patch.object(pipeline, "load_ppg", side_effect=lambda path: read_signal_range(path, start, end, config.timezone)))
            stack.enter_context(patch.object(pipeline, "load_acc", side_effect=lambda path: read_signal_range(path, start, end, config.timezone)))
            stack.enter_context(patch.object(paper, "load_sqa", return_value=model))
            result = pipeline.run_hrv_pipeline_from_config(config)
        new_path = result["output_dir"]/"hrv_windows_all.csv"
        candidates = parse_windows(pd.read_csv(new_path), config.timezone)
        if candidates.empty:
            raise ValueError(f"Subject {participant} yielded no five-minute candidates; preserve and review this failure")
        comparison = compare_same_windows(candidates, old, historical)
        comparison["participant"] = participant
        comparison["spt_start"] = start
        comparison["legacy_day"] = spec["legacy_day"]
        comparison.to_csv(output/f"{participant}_window_comparison.csv", index=False)
        old.to_csv(output/f"{participant}_previous_native_windows.csv", index=False)
        summary = summarize(comparison, old, participant)
        summary.update(spt_start=start, spt_end=end, legacy_day=spec["legacy_day"])
        summaries.append(summary)
        combined.append(comparison)
        after = {str(path): digest(path) for path in (old_path, old_ibi_path, selected_path)}
        if before != after:
            raise RuntimeError("Historical reference files changed during the comparison")
        manifest["subjects"].append({"participant": participant, "legacy_sha256": before,
                                     "saved_metric_reproduction_max_error": parity,
                                     "new_output_dir": str(result["output_dir"]),
                                     "new_provenance_sha256": digest(result["output_dir"]/"hrv_provenance.json"),
                                     "summary": summary})
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        print(json.dumps({k: summary[k] for k in ("participant", "new_candidates", "new_retained", "paired_candidates", "paired_retained")}), flush=True)
    all_windows = pd.concat(combined, ignore_index=True)
    all_windows.to_csv(output/"window_comparison_all.csv", index=False)
    pd.DataFrame(summaries).to_csv(output/"subject_summary.csv", index=False)
    plot_comparison(all_windows, output)
    manifest["completed"] = True
    manifest["n_compared_windows"] = int(all_windows.paired.sum())
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"Completed comparison: {output}", flush=True)


if __name__ == "__main__":
    main()
