"""Recalculate saved SleepNet labels in fixed VH2015 SPTs; no model inference."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from .comparison import ComparisonConfig, _complete, _nightly, summarize_nightly


SPT_DEFINITION = "common_vh2015_spt"


def sleepnet_metrics_in_fixed_spt(windows, epochs):
    """Use every scored label in fixed windows, with no sleep-bout minimum.

    Total wake includes leading/trailing wake. WASO includes observed wake
    between first and last sleep; with no observed sleep it is undefined.
    Unknown time breaks runs and transitions and contributes neither state.
    """
    out = windows.copy()
    for column in ("spt_start", "spt_end"):
        out[column] = pd.to_datetime(out[column], format="mixed")
    out["spt_dur"] = out.spt_end - out.spt_start
    if out.spt_dur.le(pd.Timedelta(0)).any():
        raise ValueError("Fixed SPT windows must have positive durations.")
    out["spt_found"] = out.spt_start.notna() & out.spt_end.notna()
    # Unknown duration is the complement of scored intervals. Removing missing
    # labels still breaks continuity through their timestamp gaps, and avoids
    # interpreting duplicated unscored DST placeholders as actual observations.
    data = epochs.loc[epochs.raw_label.notna()].copy()
    for column in ("start", "end"):
        data[column] = pd.to_datetime(data[column], format="mixed")
    # Exported naive wall-clock grids can repeat at DST outside the supplied
    # inference windows. Those unscored placeholders do not enter this analysis.
    inside = pd.Series(False, index=data.index)
    for row in out.loc[out.spt_found].itertuples(index=False):
        inside |= data.start.lt(row.spt_end) & data.end.gt(row.spt_start)
    data = data.loc[inside]
    data = data.sort_values("start").reset_index(drop=True)
    if (data[["start", "end"]].isna().any().any() or data.end.le(data.start).any()
            or data.start.lt(data.end.shift()).any()):
        raise ValueError("Prediction epochs must have valid, nonoverlapping intervals.")
    if (data.raw_label.notna() & ~data.raw_label.isin(range(5))).any():
        raise ValueError("SleepNet labels must be 0–4 or missing.")

    duration_columns = ["TST", "WASO", "longest_bout", "max_wake_gap", "observed_tst", "observed_wake",
                        "wake_in_spt", "pre_sleep_wake", "post_sleep_wake", "longest_wake_in_spt",
                        "unscored_dur_in_spt"]
    for column in duration_columns:
        out[column] = pd.Series(pd.NaT, index=out.index, dtype="timedelta64[ns]")
    for column in ["n_bouts", "n_awakenings", "sleep_efficiency", "sleep_efficiency_scored",
                   "prediction_coverage_fraction", "awakenings_per_hour_spt",
                   "fragmentation_awakenings_per_hour_tst", "first_sleep_latency_min"]:
        out[column] = np.nan
    for column in ("sleep_onset_proxy", "wake_time_proxy"):
        out[column] = pd.Series(pd.NaT, index=out.index, dtype=out.spt_start.dtype)
    out["sleep_midpoint"] = out.spt_start + out.spt_dur/2
    out["sleep_metrics_available"] = False
    out["sleep_metrics_complete"] = False
    out["sleep_metrics_basis"] = "scored_epochs"
    out["metrics_spt_definition"] = SPT_DEFINITION
    out["sleepnet_boundary_rule_applied"] = False
    out["sleep_metrics_status"] = "no_vh2015_spt"

    for idx, row in out.iterrows():
        if not row.spt_found:
            continue
        selected = data.loc[data.start.lt(row.spt_end) & data.end.gt(row.spt_start)].copy().reset_index(drop=True)
        selected["start"] = selected.start.clip(lower=row.spt_start)
        selected["end"] = selected.end.clip(upper=row.spt_end)
        durations = selected.end - selected.start
        asleep = selected.raw_label.gt(0).fillna(False)
        awake = selected.raw_label.eq(0).fillna(False)
        known = durations[asleep | awake].sum()
        unknown = row.spt_dur - known
        tst, wake = durations[asleep].sum(), durations[awake].sum()
        out.loc[idx, ["observed_tst", "observed_wake", "unscored_dur_in_spt"]] = [tst, wake, unknown]
        out.loc[idx, "prediction_coverage_fraction"] = known / row.spt_dur
        if known == pd.Timedelta(0):
            out.loc[idx, "sleep_metrics_status"] = "no_scored_epochs"
            continue
        complete = unknown <= pd.Timedelta(microseconds=1)
        out.loc[idx, "sleep_metrics_available"] = True
        out.loc[idx, "sleep_metrics_complete"] = complete
        out.loc[idx, "sleep_metrics_status"] = "complete" if complete else "computed_from_scored_epochs"
        out.loc[idx, "TST"] = tst
        out.loc[idx, "wake_in_spt"] = wake
        out.loc[idx, "sleep_efficiency"] = tst / row.spt_dur
        out.loc[idx, "sleep_efficiency_scored"] = tst / known
        continuous = selected.start.eq(selected.end.shift())
        if "inference_window_id" in selected:
            continuous &= selected.inference_window_id.eq(selected.inference_window_id.shift()).fillna(False)

        def runs(mask):
            starts = mask & ~(continuous & mask.shift(fill_value=False))
            return durations[mask].groupby(starts.cumsum()[mask]).sum()

        sleep_runs, wake_runs = runs(asleep), runs(awake)
        out.loc[idx, "n_bouts"] = len(sleep_runs)
        out.loc[idx, "longest_bout"] = sleep_runs.max() if len(sleep_runs) else pd.Timedelta(0)
        out.loc[idx, "longest_wake_in_spt"] = wake_runs.max() if len(wake_runs) else pd.Timedelta(0)
        out.loc[idx, "n_awakenings"] = 0
        out.loc[idx, "awakenings_per_hour_spt"] = 0
        if not asleep.any():
            # A scored all-wake night has valid zero TST/efficiency, but no
            # observed onset/offset from which to define interior WASO.
            continue
        onset, offset = selected.loc[asleep, "start"].min(), selected.loc[asleep, "end"].max()
        interior_wake = awake & selected.start.ge(onset) & selected.end.le(offset)
        awakenings = int((interior_wake & continuous & asleep.shift(fill_value=False)).sum())
        interior_runs = runs(interior_wake)
        out.loc[idx, "sleep_onset_proxy"] = onset
        out.loc[idx, "wake_time_proxy"] = offset
        out.loc[idx, "first_sleep_latency_min"] = (onset-row.spt_start).total_seconds()/60
        out.loc[idx, "WASO"] = durations[interior_wake].sum()
        out.loc[idx, "pre_sleep_wake"] = durations[awake & selected.end.le(onset)].sum()
        out.loc[idx, "post_sleep_wake"] = durations[awake & selected.start.ge(offset)].sum()
        out.loc[idx, "max_wake_gap"] = interior_runs.max() if len(interior_runs) else pd.Timedelta(0)
        out.loc[idx, "n_awakenings"] = awakenings
        out.loc[idx, "awakenings_per_hour_spt"] = awakenings/(row.spt_dur.total_seconds()/3600)
        out.loc[idx, "fragmentation_awakenings_per_hour_tst"] = awakenings/(tst.total_seconds()/3600)
    return out


def recalculate_common_spt(run_dir, output_dir=None):
    """Validate saved subjects and write a separate derived metrics collection.

    VH2015 baseline metrics and source selection are preserved. Only SleepNet
    metrics are recalculated. No acceleration/model/runtime is accessed.
    """
    run_dir = Path(run_dir).resolve()
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("sleepnet_inference_window") != "vh2015_spt" or manifest.get("sleepnet_inference_padding_minutes") != 0:
        raise ValueError("Common-SPT recalculation requires saved VH2015-SPT inference with zero padding.")
    config = ComparisonConfig(**manifest["configuration"])
    subjects = sorted(pd.read_csv(run_dir/"paired_nights.csv", dtype={"participant": str}).participant.unique())
    vh_tables, sn_tables, completions = [], [], {}
    for number, subject in enumerate(subjects, 1):
        folder = run_dir / "subjects" / subject
        if not _complete(folder):
            raise ValueError(f"Saved outputs failed verification for {subject}.")
        completions[subject] = hashlib.sha256((folder/"complete.json").read_bytes()).hexdigest()
        original = pd.read_csv(folder/"vh2015/sleep_output_all_guiders.csv")
        nonwear = pd.read_csv(folder/"sleepnet/sleep_nonwear_windows.csv")
        for column in ("start", "end"):
            nonwear[column] = pd.to_datetime(nonwear[column], format="mixed")
        tables = []
        for source, windows in original.groupby("guider_source", sort=False):
            token = source.lower().replace(" ", "_")
            inputs = pd.read_csv(folder/"sleepnet"/f"sleep_sleepnet_inference_windows_{token}.csv")
            expected = windows[["spt_start", "spt_end"]].apply(lambda s: pd.to_datetime(s, format="mixed")).dropna().drop_duplicates()
            inputs = inputs[["spt_start", "spt_end"]].apply(lambda s: pd.to_datetime(s, format="mixed"))
            pd.testing.assert_frame_equal(inputs.sort_values("spt_start").reset_index(drop=True),
                                          expected.sort_values("spt_start").reset_index(drop=True), check_dtype=False)
            labels = pd.read_csv(folder/"sleepnet"/f"sleep_sleepnet_epochs_{token}.csv")
            result = sleepnet_metrics_in_fixed_spt(windows, labels)
            result["sleep_wake_algorithm"] = "sleepnet"
            tables.append(result)
        info = pd.read_csv(folder/"sleepnet/recording_info.csv").iloc[0].to_dict()
        sn = _nightly(dict(sleep_output_all_df=pd.concat(tables, ignore_index=True),
                          nonwear_df=nonwear, info=info), config, subject)
        for column in ("wake_in_spt", "pre_sleep_wake", "post_sleep_wake", "longest_wake_in_spt"):
            sn[f"{column}_min"] = pd.to_timedelta(sn[column]).dt.total_seconds()/60
        vh = pd.read_csv(folder/"vh2015_nightly.csv", dtype={"participant": str})
        vh["metrics_spt_definition"] = SPT_DEFINITION
        vh_tables.append(vh)
        sn_tables.append(sn)
        if number == 1 or number % 20 == 0 or number == len(subjects):
            print(f"Recalculated {number}/{len(subjects)} saved subjects", flush=True)
    reports = summarize_nightly(pd.concat(vh_tables, ignore_index=True), pd.concat(sn_tables, ignore_index=True),
                                min_valid_nights=config.min_valid_nights)
    paired = reports["paired"]
    for boundary in ("spt_start", "spt_end"):
        a, b = paired[f"{boundary}_vh2015"], paired[f"{boundary}_sleepnet"]
        if not (a.eq(b) | (a.isna() & b.isna())).all():
            raise AssertionError("Common SPT boundaries differ between algorithms.")
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = run_dir / f"common_spt_metrics_{stamp}_{uuid.uuid4().hex[:6]}"
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    for key, filename in [("nightly", "nightly.csv"), ("paired", "paired_nights.csv"),
                          ("participants", "participant_differences.csv"), ("summary", "difference_summary.csv")]:
        reports[key].to_csv(output_dir/filename, index=False)
    provenance = dict(source_run=str(run_dir), created_utc=datetime.now(timezone.utc).isoformat(),
                      source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                      source_completion_sha256=completions, metrics_spt_definition=SPT_DEFINITION,
                      sleepnet_boundary_rule_applied=False, inference_rerun=False,
                      vh2015_baseline="unchanged saved vh2015_nightly.csv",
                      wake_in_spt="all scored wake inside fixed VH2015 SPT, including leading/trailing wake",
                      WASO="scored wake between first and last observed SleepNet sleep; undefined without sleep",
                      unknown_policy="neither sleep nor wake; reported separately; breaks runs and transitions",
                      efficiency_denominator="elapsed common VH2015 SPT",
                      code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      subjects=len(subjects), paired_windows=len(paired), eligible_pairs=int(paired.paired_eligible.sum()))
    (output_dir/"provenance.json").write_text(json.dumps(provenance, indent=2))
    return output_dir, reports
