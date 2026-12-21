"""Five-minute systolic-foot HRV with frozen ACC + SQA-PhysMD selection.

This is a wearable-only adaptation of the reviewed paper workflow. Sleep bounds
come from the existing DARE selector; ECG eligibility is a validation concern.
"""
from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dare_wearables.common.output_state import OutputRun, signature
from dare_wearables.common.recording import continuous_intersections, in_timezone, timestamp_in_timezone
from . import pipeline as legacy
from .config import HRVConfig
from .heart_rate_fragmentation import compute_HRF
from .sqa import ASSET_HASHES, UPSTREAM_COMMIT, infer_quality, load_sqa, sha256


METHOD = "acc_sqa_5min"
METRICS = ("rmssd", "sdnn", "PIP", "mean_hr")
FROZEN = {
    "revision": 2, "method": METHOD, "window_seconds": 300, "step_seconds": 60,
    "cadence_rtol": 1e-5, "cadence_atol_seconds": 2e-8,
    "grid": "night SPT start + k*60 seconds; full windows inside one quiet support only",
    "landmark": "MSPTDfast second return: native systolic feet",
    "acc_threshold_g": .035, "acc_merge_gap_s": 5, "acc_min_burst_s": 2, "acc_end_padding_s": 1,
    "ibi": "local Kubios iterative=False; mask <0.3 or >2.0 s; linear interpolation within quiet support",
    "interval_membership": "inclusive interval-end time; original adjacency preserved",
    "sqa_commit": UPSTREAM_COMMIT, "sqa_asset_sha256": ASSET_HASHES,
    "sqa_context_s": 10, "sqa_hop_s": 5, "sqa_seed": 0,
    "sqa_artifact_threshold": .5, "sqa_max_artifact_fraction": .1,
    "sqa_min_artifact_run_s": 0, "sqa_require_complete_support": True,
    "rmssd_units": "ms", "sdnn": "sample SD, ddof=1, ms", "PIP_units": "fraction",
    "mean_hr": "mean(60 / cleaned_IBI_seconds), bpm",
    "summary": "nightly means and medians without metric-value trimming; participant medians require 3 nights",
}
OUTPUT_NAMES = (
    "hrv_night.csv", "hrv_windows_all.csv", "ibi_quiet.parquet", "beats_quiet.parquet",
    "sqa_samples.parquet", "sqa_inference_windows.csv", "quiet_periods.csv",
    "hrv_sleep_windows_selected.csv", "hrv_nightly_summary.csv", "hrv_participant_summary.csv",
    "hrv_provenance.json",
)
WINDOW_COLUMNS = [
    "participant", "visit", "day", "source_night_id", "sleep_window_source", "priority_rank",
    "window_id", "support_id", "quiet_segment_id", "window_start", "window_end", "time",
    "window_length_s", "quiet_segment_length_s", "n_beats", "n_artifacts_segment",
    "n_interpolated_beats", "interpolated_fraction", "contains_interpolated_beats",
    "artifact_seconds", "artifact_fraction", "unscored_seconds", "has_complete_quality",
    "quality_pass", "metrics_valid", "retained", "rejection_reason", *METRICS,
]
IBI_COLUMNS = ["ibi", "ibi_raw", "ibi_masked", "interpolated", "artifact_flag", "bound_flag",
               "start_time", "end_time", "left_beat_id", "right_beat_id", "interval_id",
               "quiet_segment_id", "support_id", "day"]
QUIET_COLUMNS = ["day", "support_id", "quiet_segment_id", "start", "end", "duration_s", "status"]


def fixed_windows(start, end, anchor):
    """Full five-minute windows on a persistent one-minute night grid."""
    step = pd.Timedelta(minutes=1)
    length = pd.Timedelta(minutes=5)
    k = max(0, int(np.ceil((start - anchor) / step)))
    while anchor + k * step + length <= end:
        left = anchor + k * step
        yield k, left, left + length
        k += 1


def window_quality(samples, start, end, frequency):
    """Integrate native sample support over [start, end); unknown stays unknown."""
    dt = 1. / frequency
    index = samples.index
    a = max(0, index.searchsorted(start, side="right") - 1)
    b = index.searchsorted(end, side="left")
    local = samples.iloc[a:b]
    offsets = (local.index.asi8 - start.value) / 1e9
    duration = (end - start).total_seconds()
    weights = np.maximum(0., np.minimum(offsets + dt, duration) - np.maximum(offsets, 0.))
    scores = local.artifact_score.to_numpy(float)
    known = np.isfinite(scores)
    unscored = max(0., duration - float(weights[known].sum()))
    bad = float(weights[known & (scores >= .5)].sum())
    return {"artifact_seconds": bad, "artifact_fraction": bad / duration,
            "unscored_seconds": unscored, "has_complete_quality": unscored <= 1e-6,
            "quality_pass": unscored <= 1e-6 and bad / duration <= .1 + 1e-12}


def interval_metrics(values):
    """The legacy formulas on one complete, ordered cleaned interval sequence."""
    values = np.asarray(values, float)
    if len(values) < 30 or not np.isfinite(values).all() or (values <= 0).any():
        return dict.fromkeys(METRICS, np.nan)
    ms = values * 1000
    return {"rmssd": float(np.sqrt(np.mean(np.diff(ms) ** 2))),
            "sdnn": float(np.std(ms, ddof=1)), "PIP": float(compute_HRF(ms)),
            "mean_hr": float(np.mean(60000 / ms))}


def _measure_quiet(ibi, samples, q, night, day, participant, visit, support_id, quiet_id, n_artifacts):
    rows = []
    for window_id, left, right in fixed_windows(q.start, q.end, night.spt_start):
        local = ibi.loc[left:right]
        stats = window_quality(samples, left, right, 64)
        metrics = interval_metrics(local.ibi.to_numpy())
        valid = all(np.isfinite(list(metrics.values())))
        reasons = []
        if not stats["has_complete_quality"]:
            reasons.append("incomplete_quality")
        if stats["artifact_fraction"] > .1 + 1e-12:
            reasons.append("poor_ppg_over_10pct")
        if not valid:
            reasons.append("insufficient_or_invalid_intervals")
        rows.append({"participant": participant, "visit": visit, "day": day,
            "source_night_id": night.source_night_id, "sleep_window_source": night.sleep_window_source,
            "priority_rank": night.priority_rank, "window_id": window_id, "support_id": support_id,
            "quiet_segment_id": quiet_id, "window_start": left, "window_end": right,
            "time": left + (right - left) / 2, "window_length_s": 300.,
            "quiet_segment_length_s": (q.end - q.start).total_seconds(), "n_beats": len(local),
            "n_artifacts_segment": n_artifacts, "n_interpolated_beats": int(local.interpolated.sum()),
            "interpolated_fraction": local.interpolated.mean(),
            "contains_interpolated_beats": bool(local.interpolated.any()),
            **stats, "metrics_valid": valid, "retained": stats["quality_pass"] and valid,
            "rejection_reason": ";".join(reasons), **metrics})
    return rows


def _union_bursts(bursts, start, end):
    """Apply the frozen two-second cutoff and one-second padding, then union."""
    used = []
    for row in bursts.sort_values("start").itertuples(index=False):
        if (row.end - row.start).total_seconds() < 2:
            continue
        left, right = max(start, row.start), min(end, row.end + pd.Timedelta(seconds=1))
        if used and left <= used[-1][1]:
            used[-1][1] = max(used[-1][1], right)
        elif right > left:
            used.append([left, right])
    return pd.DataFrame(used, columns=["start", "end"])


def _union_seconds(frame):
    intervals = sorted(zip(frame.window_start, frame.window_end))
    total = 0.
    if intervals:
        left, right = intervals[0]
        for start, end in intervals[1:]:
            if start > right:
                total += (right - left).total_seconds()
                left, right = start, end
            else:
                right = max(right, end)
        total += (right - left).total_seconds()
    return total


def summarize_windows(windows, nights, participant, visit):
    """Retain zero metrics, count nights, and avoid double-counting window overlap."""
    rows = []
    for day, night in enumerate(nights.itertuples(index=False), 1):
        candidates = windows.loc[windows.day.eq(day)]
        kept = candidates.loc[candidates.retained.astype(bool)]
        duration = (night.spt_end - night.spt_start).total_seconds()
        coverage = _union_seconds(kept)
        row = {"participant": participant, "visit": visit, "day": day,
               "source_night_id": night.source_night_id, "sleep_window_source": night.sleep_window_source,
               "spt_start": night.spt_start, "spt_end": night.spt_end,
               "n_candidate_windows": len(candidates), "n_retained_windows": len(kept),
               "retained_seconds": coverage, "analysis_seconds": duration,
               "retained_fraction": coverage / duration if duration else np.nan}
        for metric in METRICS:
            row[metric + "_mean"] = kept[metric].mean()
            row[metric + "_median"] = kept[metric].median()
        rows.append(row)
    nightly = pd.DataFrame(rows)
    summary = {"subject": participant, "visit": visit, "hrv_method": METHOD,
               "hrv_n_windows": int(windows.retained.sum()),
               "hrv_n_valid_nights": int(nightly.n_retained_windows.gt(0).sum()) if len(nightly) else 0}
    for metric in METRICS:
        count = int(nightly[metric + "_mean"].notna().sum()) if len(nightly) else 0
        summary[f"hrv_{metric}_n_valid_nights"] = count
        for statistic in ("mean", "median"):
            summary[f"hrv_{metric}_nightly_{statistic}_median"] = (
                nightly[metric + "_" + statistic].median() if count >= 3 else np.nan)
    return nightly, pd.DataFrame([summary])


def run_acc_sqa_pipeline(config: HRVConfig, *, participant: str, visit: str):
    """Write the new profile to an independent silver root; never overwrite legacy."""
    input_root, output_root = Path(config.input_root).resolve(), Path(config.output_root).resolve()
    sleep_root = Path(config.sleep_output_root or config.input_root).resolve()
    if (output_root == input_root or output_root.is_relative_to(input_root)
            or input_root.is_relative_to(output_root)
            or output_root == sleep_root or output_root.is_relative_to(sleep_root)
            or sleep_root.is_relative_to(output_root)):
        raise ValueError("acc_sqa_5min requires a separate, nonoverlapping silver output_root.")
    if (config.sampling_frequency != 64 or not np.isclose(config.threshold_bursts, .035)
            or pd.Timedelta(config.min_window) != pd.Timedelta(minutes=1)
            or pd.Timedelta(config.max_window) != pd.Timedelta(minutes=5)
            or pd.Timedelta(config.window_step) != pd.Timedelta(minutes=1)
            or config.min_beats_per_window != 30):
        raise ValueError("acc_sqa_5min uses the frozen 64-Hz, 0.035-g, 1/5/1-minute, 30-interval settings.")
    for value in (config.output_subdir, config.burst_output_subdir):
        if Path(value).is_absolute() or ".." in Path(value).parts or not Path(value).parts:
            raise ValueError("HRV output subdirectories must be relative and contained in the new silver root.")
    output = legacy.build_hrv_output_dir(output_root, participant=participant, visit=visit,
                                        sensor=config.sensor, output_subdir=config.output_subdir)
    burst_dir = legacy.build_nocturnal_bursts_output_dir(output_root, participant=participant, visit=visit,
                                                       sensor=config.sensor, burst_output_subdir=config.burst_output_subdir)
    output.mkdir(parents=True, exist_ok=True)
    burst_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output / name for name in OUTPUT_NAMES}
    paths.update({name: burst_dir / name for name in ("nocturnal_bursts.csv", "bursts_used.csv")})
    run = OutputRun(output / "hrv_completion.json", paths.values())
    result = {"participant": participant, "visit": visit, "method": METHOD, "output_dir": output,
              "hrv_output_path": paths["hrv_night.csv"], "ibi_output_path": paths["ibi_quiet.parquet"],
              "bursts_output_path": paths["nocturnal_bursts.csv"],
              "nightly_summary_path": paths["hrv_nightly_summary.csv"],
              "participant_summary_path": paths["hrv_participant_summary.csv"]}
    try:
        files = legacy.find_empatica_heart_rate_files(input_root, participant, visit, config.sensor)
        if files["ppg"] is None or files["acc"] is None:
            run.clear()
            return {**result, "status": "skipped", "reason": "Missing ppg.parquet or acc.parquet"}
        nights, source, source_kind = legacy._load_selected_sleep_windows(
            sleep_output_root=sleep_root, sleep_windows_path=config.sleep_windows_path,
            output_root=output_root, participant=participant, visit=visit, sensor=config.sensor,
            sleep_output_subdir=config.sleep_output_subdir, sleep_output_filename=config.sleep_output_filename,
            sleep_guider_priority=config.sleep_guider_priority, sleep_subject_col="subject",
            sleep_start_col="spt_start_sleeplog", sleep_end_col="spt_end_sleeplog")
        if nights.empty:
            run.clear()
            return {**result, "status": "skipped", "reason": "No sleep windows found"}
        nights = nights.copy()
        for column in ("spt_start", "spt_end"):
            nights[column] = nights[column].map(lambda t: timestamp_in_timezone(t, config.timezone))
        from dare_wearables.wrist.data_io.recording_window import recording_window, clip_signal, clip_intervals, save_window
        window = recording_window(files["acc"], config.recruitment_tracker_path, subject=participant, visit=visit)
        nights = clip_intervals(nights, window)
        implementations = [Path(__file__), Path(legacy.__file__), Path(__file__).with_name("sqa.py"),
                           *[Path(__file__).with_name(name + ".py") for name in
                             ("kubios", "ppg_beat_detection", "detect_acc_bursts", "compute_acc_metrics",
                              "quiet_periods", "heart_rate_fragmentation", "io", "config")],
                           Path(__file__).parents[2] / "common/recording.py",
                           Path(__file__).parents[2] / "common/output_state.py",
                           Path(__file__).parents[1] / "data_io/recording_window.py"]
        versions = {}
        for package in ("numpy", "pandas", "scipy", "neurokit2", "torch"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        parameters = {"config": {k: v for k, v in asdict(config).items() if k != "skip_existing"},
                      "participant": participant, "visit": visit, "frozen": FROZEN, "versions": versions,
                      "code_sha256": {p.name: sha256(p) for p in implementations},
                      "selected_nights": nights.to_json(date_format="iso"),
                      "recording_window": window.to_dict() if window else None}
        inputs = [files["ppg"], files["acc"], source, config.recruitment_tracker_path]
        if window:
            run.outputs.append(output / "recording_window.json")
        key = signature(parameters, inputs)
        if config.skip_existing and run.reusable(key):
            return {**result, "status": "skipped", "reason": "HRV already computed"}
        run.clear()
        ppg = clip_signal(in_timezone(legacy.load_ppg(files["ppg"]), config.timezone), window)
        acc = clip_signal(in_timezone(legacy.load_acc(files["acc"]), config.timezone), window)
        save_window(output, window)
        if "ppg" not in ppg or acc.shape[1] != 3:
            raise ValueError("HRV requires a ppg column and three accelerometer axes.")
        # Removing nonfinite samples preserves timestamp holes for the shared splitter.
        ppg = ppg.loc[np.isfinite(ppg.ppg)]
        acc = acc.loc[np.isfinite(acc.to_numpy()).all(axis=1)]
        windows, intervals, beats, quality, inference, quiet_rows, raw_bursts, used_bursts = ([] for _ in range(8))
        model = model_config = None
        model_report = None
        support_id = next_beat = next_interval = 0
        dt = pd.Timedelta(seconds=1 / 64)
        for day, night in enumerate(nights.itertuples(index=False), 1):
            night_start, night_end = night.spt_start, night.spt_end
            portions = continuous_intersections(
                acc.loc[(acc.index >= night_start) & (acc.index < night_end)],
                ppg.loc[(ppg.index >= night_start) & (ppg.index < night_end)],
                gap_seconds=1.5 / 64, acc_frequency=64, ppg_frequency=64, split_irregular=True,
                cadence_rtol=FROZEN["cadence_rtol"], cadence_atol_seconds=FROZEN["cadence_atol_seconds"])
            for acc_part, ppg_part in portions:
                support_id += 1
                start = max(acc_part.index[0], ppg_part.index[0])
                end = min(night_end, acc_part.index[-1] + dt, ppg_part.index[-1] + dt)
                if (end - start).total_seconds() < 60:
                    continue
                bursts = legacy.detect_bursts(legacy.compute_acc_SMV(acc_part), sampling_rate=64, alfa=.035)
                raw_bursts.append(bursts.assign(day=day, support_id=support_id))
                used = _union_bursts(bursts, start, end)
                used_bursts.append(used.assign(day=day, support_id=support_id))
                quiet = legacy.build_quiet_periods(start, end, used)
                # SQA sees the whole physical support, retaining its original context.
                q_samples = None
                has_candidate = any(next(fixed_windows(q.start, q.end, night_start), None) is not None
                                    for q in quiet.itertuples(index=False))
                if has_candidate:
                    if model is None:
                        model, model_config, model_report = load_sqa(config.sqa_cache_dir or output_root / ".models/sqa_physmd")
                    times = (ppg_part.index.asi8 - ppg_part.index[0].value) / 1e9
                    q_samples, q_windows = infer_quality(ppg_part.ppg.to_numpy(), times, model, model_config,
                                                         step_s=5., seed=0)
                    q_samples.index = ppg_part.index
                    quality.append(q_samples.assign(day=day, support_id=support_id))
                    for column in ("start_s", "end_s"):
                        q_windows[column.replace("_s", "_time")] = ppg_part.index[0] + pd.to_timedelta(q_windows[column], unit="s")
                    inference.append(q_windows.assign(day=day, support_id=support_id))
                for q in quiet.itertuples(index=False):
                    quiet_id = len(quiet_rows)
                    seconds = (q.end - q.start).total_seconds()
                    record = {"day": day, "support_id": support_id, "quiet_segment_id": quiet_id,
                              "start": q.start, "end": q.end, "duration_s": seconds, "status": "too_short"}
                    quiet_rows.append(record)
                    if seconds < 60:
                        continue
                    signal = ppg_part.loc[(ppg_part.index > q.start) & (ppg_part.index < q.end)]
                    if len(signal) < 60 * 64:
                        continue
                    _, onsets = legacy.MSPTDfast(signal.ppg.to_numpy(), sampling_rate=64)
                    if onsets is None or len(onsets) < 4:
                        record["status"] = "insufficient_beats"
                        empty = pd.DataFrame(columns=IBI_COLUMNS, index=pd.DatetimeIndex([], tz=signal.index.tz))
                        windows.extend(_measure_quiet(empty, q_samples, q, night, day, participant, visit,
                                                      support_id, quiet_id, 0))
                        continue
                    onsets = np.asarray(onsets, dtype=int)
                    if (np.diff(onsets) <= 0).any() or (onsets < 0).any() or (onsets >= len(signal)).any():
                        raise ValueError("MSPTDfast returned invalid or unordered foot positions.")
                    times = signal.index[onsets]
                    raw = pd.Series(np.diff(times.asi8) / 1e9, index=times[1:])
                    artifacts, _ = legacy.signal_fixpeaks(raw.to_numpy().copy(), 64, iterative=False)
                    flagged = np.unique(np.concatenate([artifacts[k] for k in ("ectopic", "missed", "extra", "longshort")])).astype(int)
                    flagged = flagged[(flagged >= 0) & (flagged < len(raw))]
                    artifact_mask = np.zeros(len(raw), bool)
                    artifact_mask[flagged] = True
                    bounds = (raw < .3) | (raw > 2.)
                    masked = raw.mask(artifact_mask | bounds.to_numpy())
                    filled = masked.isna()
                    clean = masked.interpolate(method="linear", limit_direction="both")
                    beat_ids = np.arange(next_beat, next_beat + len(times))
                    next_beat += len(times)
                    ibi = pd.DataFrame({"ibi": clean, "ibi_raw": raw, "ibi_masked": masked,
                        "interpolated": filled, "artifact_flag": artifact_mask, "bound_flag": bounds,
                        "start_time": times[:-1], "end_time": times[1:], "left_beat_id": beat_ids[:-1],
                        "right_beat_id": beat_ids[1:], "interval_id": np.arange(next_interval, next_interval + len(raw)),
                        "quiet_segment_id": quiet_id, "support_id": support_id, "day": day})
                    next_interval += len(raw)
                    intervals.append(ibi)
                    beats.append(pd.DataFrame({"beat_id": beat_ids, "ppg": signal.ppg.iloc[onsets].to_numpy(),
                                               "quiet_segment_id": quiet_id, "support_id": support_id, "day": day}, index=times))
                    record["status"] = "processed"
                    windows.extend(_measure_quiet(ibi, q_samples, q, night, day, participant, visit,
                                                  support_id, quiet_id, len(flagged)))
        candidates = pd.DataFrame(windows, columns=WINDOW_COLUMNS)
        if candidates.duplicated(["day", "window_id"]).any():
            raise ValueError("Overlapping supports generated duplicate night-grid windows.")
        accepted = candidates.loc[candidates.retained.astype(bool)].copy()
        candidates.to_csv(paths["hrv_windows_all.csv"], index=False)
        accepted.to_csv(paths["hrv_night.csv"], index=False)
        def concatenate(frames, columns):
            return pd.concat(frames) if frames else pd.DataFrame(columns=columns)
        concatenate(intervals, IBI_COLUMNS).to_parquet(paths["ibi_quiet.parquet"])
        concatenate(beats, ["beat_id", "ppg", "quiet_segment_id", "support_id", "day"]).to_parquet(paths["beats_quiet.parquet"])
        concatenate(quality, ["time_s", "artifact_score", "quality_score", "n_predictions", "invalid_input", "day", "support_id"]).to_parquet(paths["sqa_samples.parquet"])
        concatenate(inference, ["start_time", "end_time", "status", "day", "support_id"]).to_csv(paths["sqa_inference_windows.csv"], index=False)
        pd.DataFrame(quiet_rows, columns=QUIET_COLUMNS).to_csv(paths["quiet_periods.csv"], index=False)
        concatenate(raw_bursts, ["start", "end", "day", "support_id"]).to_csv(paths["nocturnal_bursts.csv"], index=False)
        concatenate(used_bursts, ["start", "end", "day", "support_id"]).to_csv(paths["bursts_used.csv"], index=False)
        nights.to_csv(paths["hrv_sleep_windows_selected.csv"], index=False)
        nightly, participant_summary = summarize_windows(candidates, nights, participant, visit)
        nightly.to_csv(paths["hrv_nightly_summary.csv"], index=False)
        participant_summary.to_csv(paths["hrv_participant_summary.csv"], index=False)
        provenance = {**parameters, "signature": key, "input_identity": [{"path": str(p), "size": Path(p).stat().st_size,
            "mtime_ns": Path(p).stat().st_mtime_ns} for p in inputs if p is not None],
            "sleep_source": source_kind, "model_load": model_report,
            "n_candidate_windows": len(candidates), "n_retained_windows": len(accepted),
            "rejection_counts": candidates.loc[~candidates.retained.astype(bool), "rejection_reason"].value_counts().to_dict()}
        paths["hrv_provenance.json"].write_text(json.dumps(provenance, indent=2, default=str))
        if signature(parameters, inputs) != key:
            raise RuntimeError("HRV input identity changed during processing; outputs invalidated.")
        run.complete(key)
        return {**result, "status": "completed", "n_hrv_windows": len(accepted),
                "n_candidate_windows": len(candidates), "n_ibi_samples": sum(map(len, intervals))}
    except Exception:
        run.clear()
        raise
