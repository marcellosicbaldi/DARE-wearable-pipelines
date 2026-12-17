from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from dare_wearables.common.recording import continuous_intersections
from dare_wearables.common.output_state import OutputRun, signature, clear_outputs_on_failure

from dare_wearables.wrist.heart_rate.config import HeartRateConfig
from dare_wearables.wrist.heart_rate.io import find_empatica_ppg_acc_files, load_acc, load_ppg


HR_TIME_POLICY = "native-segments-beliefppg-v2"
# Pinned BeliefPPG 0.3.1 InputConfig: spectral windows are 8 s, stepped by 2 s.
SPECTRAL_WINDOW_SECONDS = 8
SPECTRAL_STRIDE_SECONDS = 2


def build_heart_rate_output_dir(
    output_root: str | Path,
    *,
    participant: str,
    visit: str,
    sensor: str,
    output_subdir: str = "beliefppg",
) -> Path:
    return Path(output_root) / str(participant) / str(visit) / str(sensor) / output_subdir


def _split_recording_portions(
    acc_df: pd.DataFrame,
    ppg_df: pd.DataFrame,
    *,
    empty_gap_seconds: float = 1.0,
    min_good_portion_minutes: float = 10.0,
    acc_frequency: float | None = None,
    ppg_frequency: float | None = None,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    portions = continuous_intersections(acc_df, ppg_df, gap_seconds=empty_gap_seconds,
                                        min_seconds=60 * min_good_portion_minutes,
                                        acc_frequency=acc_frequency, ppg_frequency=ppg_frequency,
                                        split_irregular=True)
    return [a for a, _ in portions], [p for _, p in portions]


def _match_feature_windows(acc, ppg, *, acc_frequency, ppg_frequency):
    """Trim only an unmatched tail; BeliefPPG stacks ACC/PPG spectral windows.

    Independent acquisition grids can yield different sample counts over the
    same time interval. No samples are inserted, moved, averaged or resampled.
    Equal feature counts leave the original inputs unchanged.
    """
    def count(frame, frequency):
        return max(0, (len(frame) - SPECTRAL_WINDOW_SECONDS * frequency)
                   // (SPECTRAL_STRIDE_SECONDS * frequency) + 1)
    acc_count, ppg_count = count(acc, acc_frequency), count(ppg, ppg_frequency)
    common = min(acc_count, ppg_count)
    if not common:
        return acc.iloc[:0], ppg.iloc[:0]
    seconds = SPECTRAL_WINDOW_SECONDS + (common - 1) * SPECTRAL_STRIDE_SECONDS
    if acc_count > common:
        acc = acc.iloc[:int(seconds * acc_frequency)]
    if ppg_count > common:
        ppg = ppg.iloc[:int(seconds * ppg_frequency)]
    return acc, ppg


@clear_outputs_on_failure({"output_subdir": ["hr_belief.csv", "hr_completion.json", "recording_window.json",
                                            "hr_timing.json", "hr_portions.csv"]})
def run_heart_rate_pipeline(
    *,
    input_root: str | Path,
    output_root: str | Path,
    participant: str,
    recruitment_tracker_path: str | Path | None = None,
    visit: str = "T0",
    sensor: str = "Empatica",
    output_subdir: str = "beliefppg",
    ppg_frequency: int = 64,
    acc_frequency: int = 64,
    empty_gap_seconds: float = 1.0,
    min_good_portion_minutes: float = 10.0,
    min_inference_minutes: float = 5.0,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Run the BeliefPPG heart-rate workflow for one participant/visit."""
    if min_inference_minutes <= 0 or ppg_frequency <= 0 or acc_frequency <= 0:
        raise ValueError("Inference duration and sampling frequencies must be positive.")
    parameters = {k: v for k, v in locals().items() if k != "skip_existing"}
    parameters["prediction_time_basis"] = "native_ppg_midpoint_indices_v1"
    parameters["hr_time_policy"] = HR_TIME_POLICY
    output_dir = build_heart_rate_output_dir(
        output_root,
        participant=participant,
        visit=visit,
        sensor=sensor,
        output_subdir=output_subdir,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "hr_belief.csv"

    files = find_empatica_ppg_acc_files(
        input_root,
        participant=participant,
        visit=visit,
        sensor=sensor,
    )
    timing_path, portions_path = output_dir / "hr_timing.json", output_dir / "hr_portions.csv"
    run = OutputRun(output_dir / "hr_completion.json", [output_path, timing_path, portions_path])
    from dare_wearables.wrist.data_io.recording_window import recording_window, clip_signal, save_window
    window = recording_window(files["acc"], recruitment_tracker_path, subject=participant, visit=visit) if files["acc"] else None
    parameters["recording_window"] = window.to_dict() if window else None
    if window:
        run.outputs.append(output_dir / "recording_window.json")
    key = signature(parameters, [files["ppg"], files["acc"], recruitment_tracker_path])
    if skip_existing and run.reusable(key):
        return {
            "participant": participant,
            "visit": visit,
            "status": "skipped",
            "reason": "BeliefPPG heart-rate output already exists",
            "output_dir": output_dir,
            "output_path": output_path,
        }

    run.clear()

    if files["ppg"] is None or files["acc"] is None:
        return {
            "participant": participant,
            "visit": visit,
            "status": "skipped",
            "reason": "Missing ppg.parquet or acc.parquet",
            "files": files,
            "output_dir": output_dir,
        }

    try:
        from beliefppg import infer_hr_uncertainty
    except ModuleNotFoundError as exc:
        if exc.name == "beliefppg":
            raise ModuleNotFoundError(
                "Heart-rate inference requires the heart-rate extra. "
                "From the repository, run: uv sync --locked --extra heart-rate"
            ) from exc
        raise

    ppg_df = load_ppg(files["ppg"])
    acc_df = clip_signal(load_acc(files["acc"]), window)
    ppg_df = clip_signal(ppg_df, window)
    save_window(output_dir, window)
    if ppg_df.shape[1] != 1 or acc_df.shape[1] != 3:
        raise ValueError("Heart-rate inference requires one PPG column and three accelerometer axes.")

    acc_df_portions, ppg_df_portions = _split_recording_portions(
        acc_df,
        ppg_df,
        empty_gap_seconds=empty_gap_seconds,
        acc_frequency=acc_frequency,
        ppg_frequency=ppg_frequency,
        min_good_portion_minutes=min_good_portion_minutes,
    )

    hr_all = []
    time_hr_all = []
    uncertainty_all = []
    min_samples = int(acc_frequency * 60 * min_inference_minutes)
    audit = []

    for portion, (acc, ppg) in enumerate(zip(acc_df_portions, ppg_df_portions)):
        record = {"portion": portion, "acc_start": acc.index[0], "acc_last_sample": acc.index[-1],
                  "ppg_start": ppg.index[0], "ppg_last_sample": ppg.index[-1],
                  "acc_native_samples": len(acc), "ppg_native_samples": len(ppg)}
        acc, ppg = _match_feature_windows(acc, ppg, acc_frequency=acc_frequency, ppg_frequency=ppg_frequency)
        record.update(acc_input_samples=len(acc), ppg_input_samples=len(ppg),
                      acc_tail_samples_trimmed=record["acc_native_samples"]-len(acc),
                      ppg_tail_samples_trimmed=record["ppg_native_samples"]-len(ppg),
                      acc_input_last_sample=acc.index[-1] if len(acc) else None,
                      ppg_input_last_sample=ppg.index[-1] if len(ppg) else None,
                      status="below_minimum_inference", predictions=0)
        audit.append(record)
        if len(acc) < min_samples or len(ppg) < int(ppg_frequency * 60 * min_inference_minutes):
            continue

        hr, uncertainty, time_intervals = infer_hr_uncertainty(
            ppg=ppg.values.reshape(-1, 1),
            ppg_freq=ppg_frequency,
            acc=acc.values,
            acc_freq=acc_frequency,
        )
        record["status"] = "no_predictions"
        if len(hr) == 0:
            continue
        if len(hr) != len(uncertainty) or len(hr) != len(time_intervals):
            raise ValueError("BeliefPPG returned inconsistent output lengths.")
        # BeliefPPG infer_hr maps these nominal seconds to PPG sample indices.
        # Retain those samples' acquisition instants: adding nominal elapsed
        # seconds to ACC start loses independent starts and native-rate drift.
        times = np.mean(time_intervals, axis=-1)
        if not np.isfinite(times).all() or (times < 0).any() or (times >= len(ppg)/ppg_frequency).any():
            raise ValueError("BeliefPPG returned timestamps outside the recording portion.")
        positions = (times * ppg_frequency).astype(np.int64)
        if (positions >= len(ppg)).any():
            raise ValueError("BeliefPPG returned timestamps outside the recording portion.")
        hr_all.append(hr)
        uncertainty_all.append(uncertainty)
        time_hr_all.append(ppg.index.take(positions))
        record.update(status="completed", predictions=len(hr))

    pd.DataFrame(audit, columns=["portion", "acc_start", "acc_last_sample", "ppg_start", "ppg_last_sample",
        "acc_native_samples", "ppg_native_samples", "acc_input_samples", "ppg_input_samples",
        "acc_tail_samples_trimmed", "ppg_tail_samples_trimmed", "acc_input_last_sample", "ppg_input_last_sample",
        "status", "predictions"]).to_csv(portions_path, index=False)
    timing = {"hr_time_policy": HR_TIME_POLICY, "timestamp_basis": "native UTC PPG midpoint sample indices",
              "segmentation": "intersect ACC/PPG runs; split gaps and off-cadence intervals in either stream",
              "cadence_rtol": .02, "cadence_atol_seconds": 1e-6,
              "acc_frequency": acc_frequency, "ppg_frequency": ppg_frequency,
              "spectral_window_seconds": SPECTRAL_WINDOW_SECONDS, "spectral_stride_seconds": SPECTRAL_STRIDE_SECONDS,
              "acc_recording_samples": len(acc_df), "ppg_recording_samples": len(ppg_df),
              "eligible_portions": len(audit), "predicted_portions": len(hr_all),
              "acc_samples_in_predicted_portions": sum(r["acc_input_samples"] for r in audit if r["status"] == "completed"),
              "ppg_samples_in_predicted_portions": sum(r["ppg_input_samples"] for r in audit if r["status"] == "completed"),
              "unpredicted_support": "unknown; no filling, padding, interpolation or gap compression",
              "recording_window": window.to_dict() if window else None}
    timing_path.write_text(json.dumps(timing, indent=2) + "\n")

    if len(hr_all) == 0:
        empty_output = pd.DataFrame(columns=["hr", "uncertainty"])
        empty_output.to_csv(output_path)
        return {
            "participant": participant,
            "visit": visit,
            "status": "skipped",
            "reason": "No valid PPG/ACC portions long enough for BeliefPPG inference",
            "output_dir": output_dir,
            "output_path": output_path,
            "n_portions": len(acc_df_portions),
            "n_valid_portions": 0,
        }

    hr_belief = np.concatenate(hr_all)
    uncertainty_belief = np.concatenate(uncertainty_all)
    t_hr_belief = np.concatenate(time_hr_all)

    hr_belief_df = pd.DataFrame({
        "hr": hr_belief,
        "uncertainty": uncertainty_belief,
    }, index=t_hr_belief)

    hr_belief_df.to_csv(output_path)
    run.complete(key)

    return {
        "participant": participant,
        "visit": visit,
        "status": "completed",
        "output_dir": output_dir,
        "output_path": output_path,
        "n_portions": len(acc_df_portions),
        "n_valid_portions": len(hr_all),
        "n_heart_rate_samples": len(hr_belief_df),
    }


def run_heart_rate_from_config(
    config: HeartRateConfig,
    *,
    participant: str | None = None,
    visit: str | None = None,
) -> dict[str, Any]:
    participant_id = participant or config.participant
    if participant_id is None:
        raise ValueError("A participant must be provided via the config or function call.")

    visits = [visit] if visit is not None else config.visits
    if len(visits) != 1:
        raise ValueError("Use `run_heart_rate_batch_from_config` when processing multiple visits.")

    return run_heart_rate_pipeline(
        input_root=config.input_root,
        output_root=config.output_root,
        participant=participant_id,
        visit=visits[0],
        sensor=config.sensor,
        output_subdir=config.output_subdir,
        ppg_frequency=config.ppg_frequency,
        acc_frequency=config.acc_frequency,
        empty_gap_seconds=config.empty_gap_seconds,
        min_good_portion_minutes=config.min_good_portion_minutes,
        min_inference_minutes=config.min_inference_minutes,
        skip_existing=config.skip_existing,
        recruitment_tracker_path=config.recruitment_tracker_path,
    )


def run_heart_rate_batch_from_config(
    config: HeartRateConfig,
    *,
    participants: Iterable[str] | None = None,
    visits: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    participant_ids = list(participants) if participants is not None else None
    if participant_ids is None:
        participant_ids = [p.name for p in Path(config.input_root).iterdir() if not p.name.startswith(".")]
        participant_ids = sorted(participant_ids)

    visit_ids = list(visits) if visits is not None else config.visits
    results = []
    for visit in visit_ids:
        for participant in participant_ids:
            results.append(
                run_heart_rate_pipeline(
                    input_root=config.input_root,
                    output_root=config.output_root,
                    participant=str(participant),
                    visit=str(visit),
                    sensor=config.sensor,
                    output_subdir=config.output_subdir,
                    ppg_frequency=config.ppg_frequency,
                    acc_frequency=config.acc_frequency,
                    empty_gap_seconds=config.empty_gap_seconds,
                    min_good_portion_minutes=config.min_good_portion_minutes,
                    min_inference_minutes=config.min_inference_minutes,
                    skip_existing=config.skip_existing,
                    recruitment_tracker_path=config.recruitment_tracker_path,
                )
            )
    return results
