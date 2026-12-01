#!/usr/bin/env python3
"""Night and participant differences for a completed ACC+SQA cohort run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from dare_wearables.visualization.hrv_legacy import filter_participant_hrv

METRICS = ("rmssd", "mean_hr", "sdnn", "PIP")
POLICIES = {
    "pipeline": {"old": "filtered_median", "new": "mean",
                 "description": "Legacy nonpositive / participant median +/- 3-IQR filter, nightly median, versus new untrimmed nightly mean"},
    "same_median": {"old": "median", "new": "median",
                    "description": "Untrimmed nightly medians in both methods; common summary statistic"},
    "same_mean": {"old": "mean", "new": "mean",
                  "description": "Untrimmed nightly means in both methods; common summary statistic"},
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def require_source(record):
    p = Path(record["path"])
    stat = p.stat()
    if stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]:
        raise ValueError("Historical reference identity changed: "+str(p))
    if record.get("sha256") and digest(p) != record["sha256"]:
        raise ValueError("Historical reference checksum changed: "+str(p))


def difference(old, new):
    delta = new-old if np.isfinite(old) and np.isfinite(new) else np.nan
    percent = 100*delta/old if np.isfinite(delta) and old != 0 else np.nan
    return delta, percent


def median_or_nan(values):
    valid = values.dropna()
    return valid.median() if len(valid) else np.nan


def subject_baseline(subject):
    path = subject.get("sources", {}).get("legacy_windows")
    if path is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    require_source(path)
    original = pd.read_csv(path["path"])
    filtered, thresholds, _ = filter_participant_hrv(original, subject=subject["participant"])
    return original, filtered, thresholds


def night_rows(subject, run_root, visit, sensor, subdir):
    original, filtered, thresholds = subject_baseline(subject)
    new_folder = run_root/"silver"/subject["participant"]/visit/sensor/subdir
    new_file = new_folder/"hrv_nightly_summary.csv"
    new = pd.DataFrame()
    marker = new_folder/"cohort_subject_completion.json"
    verified = False
    if marker.exists():
        saved = json.loads(marker.read_text())
        for name, expected in saved["outputs"].items():
            if digest(new_folder/name) != expected:
                raise ValueError("Modified consolidated output: "+str(new_folder/name))
        for day, expected in saved["night_completion_sha256"].items():
            if expected is not None:
                explicit = saved.get("night_completion_paths", {}).get(day)
                p = Path(explicit) if explicit else run_root/"night_runs"/subject["participant"]/f"night_{int(day):03d}"/"night_completion.json"
                if digest(p) != expected:
                    raise ValueError("Modified night checkpoint manifest")
        verified = True
        new = pd.read_csv(new_file)
        if len(new):
            if new.day.duplicated().any():
                raise ValueError("Duplicate new nightly summary")
            new = new.set_index("day", drop=False)
    rows = []
    for spec in subject["nights"]:
        day, old_day = spec["day"], spec.get("legacy_day")
        old = original.loc[original.day.eq(old_day)] if len(original) and old_day is not None else pd.DataFrame()
        screened = filtered.loc[filtered.day.eq(old_day)] if len(filtered) and old_day is not None else pd.DataFrame()
        current = new.loc[day] if len(new) and day in new.index else pd.Series(dtype=object)
        row = {"subject": subject["participant"], "visit": visit, "day": day, "legacy_day": old_day,
               "source_night_id": spec["night"]["source_night_id"],
               "sleep_window_source": spec["night"]["sleep_window_source"],
               "spt_start": spec["night"]["spt_start"], "spt_end": spec["night"]["spt_end"],
               "processing_status": current.get("processing_status", "missing_subject_output"),
               "processing_error": current.get("processing_error", ""), "new_outputs_verified": verified,
               "old_n_windows": len(old), "old_n_5min_windows": int(old.window_length_s.eq(300).sum()) if len(old) else 0,
               "new_n_candidates": current.get("n_candidate_windows", 0),
               "new_n_windows": current.get("n_retained_windows", 0),
               "new_retained_seconds": current.get("retained_seconds", 0),
               "new_analysis_seconds": current.get("analysis_seconds", np.nan),
               "new_retained_fraction": current.get("retained_fraction", np.nan),
               "unresolved_ppg_timestamp_samples": current.get("unresolved_ppg_timestamp_samples", 0)}
        for field in ("recovered_night", "recovered_source_duplicates", "quarantined_cadence", "ppg_total_duplicate_rows_removed",
                      "ppg_conflicting_timestamp_groups", "ppg_conflicting_rows_excluded", "ppg_cadence_rows_excluded", "ppg_cadence_runs_retained"):
            row[field] = current.get(field, False if field in ("recovered_night", "recovered_source_duplicates", "quarantined_cadence") else 0)
        row["new_window_status"] = ("processing_failure" if row["processing_status"] != "completed"
            else "retained_windows" if row["new_n_windows"] > 0
            else "all_candidates_rejected" if row["new_n_candidates"] > 0 else "no_candidate_windows")
        for metric in METRICS:
            values = pd.to_numeric(old[metric], errors="coerce") if metric in old else pd.Series(dtype=float)
            cleaned = pd.to_numeric(screened[metric], errors="coerce") if metric in screened else pd.Series(dtype=float)
            row[f"old_{metric}_median"] = median_or_nan(values)
            row[f"old_{metric}_mean"] = values.mean()
            row[f"old_{metric}_filtered_median"] = median_or_nan(cleaned)
            row[f"old_{metric}_filtered_mean"] = cleaned.mean()
            row[f"old_{metric}_n_windows_after_filter"] = int(cleaned.notna().sum())
            for statistic in ("mean", "median"):
                value = current.get(metric+"_"+statistic, np.nan)
                row[f"new_{metric}_{statistic}"] = value if row["processing_status"] == "completed" else np.nan
        rows.append(row)
    return rows, thresholds


def make_night_comparison(nightly, policy):
    spec = POLICIES[policy]
    ids = ["subject", "visit", "day", "legacy_day", "source_night_id", "sleep_window_source", "spt_start", "spt_end",
           "processing_status", "processing_error", "old_n_windows", "old_n_5min_windows", "new_n_candidates",
           "new_n_windows", "new_retained_seconds", "new_retained_fraction", "unresolved_ppg_timestamp_samples"]
    ids += [name for name in ("new_outputs_verified", "new_analysis_seconds", "new_window_status", "recovered_night", "recovered_source_duplicates", "quarantined_cadence",
                             "ppg_total_duplicate_rows_removed", "ppg_conflicting_timestamp_groups",
                             "ppg_conflicting_rows_excluded", "ppg_cadence_rows_excluded", "ppg_cadence_runs_retained") if name in nightly]
    frame = nightly[ids].copy()
    frame["comparison"] = policy
    for metric in METRICS:
        frame[f"old_{metric}"] = pd.to_numeric(nightly[f"old_{metric}_{spec['old']}"], errors="coerce")
        frame[f"new_{metric}"] = pd.to_numeric(nightly[f"new_{metric}_{spec['new']}"], errors="coerce")
        frame[f"delta_{metric}"] = frame[f"new_{metric}"]-frame[f"old_{metric}"]
        denominator = frame[f"old_{metric}"].where(frame[f"old_{metric}"].ne(0))
        frame[f"percent_change_{metric}"] = 100*frame[f"delta_{metric}"]/denominator
        frame[f"paired_{metric}"] = frame[[f"old_{metric}", f"new_{metric}"]].notna().all(axis=1)
    frame["delta_PIP_percentage_points"] = 100*frame.delta_PIP
    return frame


def make_participant_comparison(nightly, subjects, visit, policy, *, matched_nights=False):
    rows = []
    specification = POLICIES[policy]
    for subject in subjects:
        group = nightly.loc[nightly.subject.eq(subject)]
        row = {"subject": subject, "visit": visit, "comparison": policy,
               "night_scope": "matched_valid_nights" if matched_nights else "all_available_nights",
               "n_selected_nights": len(group), "old_n_windows": int(group.old_n_windows.sum()),
               "new_n_windows": int(group.new_n_windows.sum()),
               "n_failed_nights": int(group.processing_status.ne("completed").sum())}
        for metric in METRICS:
            old = pd.to_numeric(group[f"old_{metric}_{specification['old']}"], errors="coerce")
            new = pd.to_numeric(group[f"new_{metric}_{specification['new']}"], errors="coerce")
            valid_old, valid_new = old.notna(), new.notna()
            common = valid_old & valid_new
            n_old, n_new, n_common = int(valid_old.sum()), int(valid_new.sum()), int(common.sum())
            row[f"old_{metric}_n_valid_nights"] = n_old
            row[f"new_{metric}_n_valid_nights"] = n_new
            row[f"{metric}_n_common_nights"] = n_common
            row[f"{metric}_n_lost_nights"] = int((valid_old & ~valid_new).sum())
            row[f"{metric}_n_gained_nights"] = int((~valid_old & valid_new).sum())
            if matched_nights:
                old_value = old.loc[common].median() if n_common >= 3 else np.nan
                new_value = new.loc[common].median() if n_common >= 3 else np.nan
            else:
                old_value = old.median() if n_old >= 3 else np.nan
                new_value = new.median() if n_new >= 3 else np.nan
            row[f"old_{metric}"] = old_value
            row[f"new_{metric}"] = new_value
            row[f"delta_{metric}"], row[f"percent_change_{metric}"] = difference(old_value, new_value)
            row[f"paired_{metric}"] = np.isfinite(old_value) and np.isfinite(new_value)
        row["delta_PIP_percentage_points"] = 100*row["delta_PIP"]
        rows.append(row)
    return pd.DataFrame(rows)


def distribution_summary(frame, *, level, policy, scope):
    rows = []
    for metric in METRICS:
        finite = frame.loc[frame[f"paired_{metric}"]]
        delta = finite[f"delta_{metric}"]
        rows.append({"level": level, "comparison": policy, "night_scope": scope, "metric": metric,
                     "units": "fraction" if metric == "PIP" else "bpm" if metric == "mean_hr" else "ms",
                     "n_entities": len(frame), "n_paired": len(finite),
                     "n_old_valid": int(frame[f"old_{metric}"].notna().sum()),
                     "n_new_valid": int(frame[f"new_{metric}"].notna().sum()),
                     "n_lost": int((frame[f"old_{metric}"].notna() & frame[f"new_{metric}"].isna()).sum()),
                     "n_gained": int((frame[f"old_{metric}"].isna() & frame[f"new_{metric}"].notna()).sum()),
                     "old_median": finite[f"old_{metric}"].median(), "new_median": finite[f"new_{metric}"].median(),
                     "delta_median": delta.median(), "delta_q25": delta.quantile(.25), "delta_q75": delta.quantile(.75),
                     "delta_mean": delta.mean(), "median_absolute_delta": delta.abs().median(),
                     "p95_absolute_delta": delta.abs().quantile(.95), "max_absolute_delta": delta.abs().max(),
                     "n_increased": int(delta.gt(1e-8).sum()), "n_decreased": int(delta.lt(-1e-8).sum()),
                     "n_unchanged_within_1e_8": int(delta.abs().le(1e-8).sum())})
    return rows


def make_plots(frames, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"rmssd": "RMSSD (ms)", "mean_hr": "Mean HR (bpm)", "sdnn": "SDNN (ms)", "PIP": "PIP (fraction)"}
    for level in ("participant", "night"):
        frame = frames[(level, "pipeline", "all_available_nights")]
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for ax, metric in zip(axes.flat, METRICS):
            local = frame.loc[frame[f"paired_{metric}"]]
            old, new = local[f"old_{metric}"], local[f"new_{metric}"]
            ax.scatter(old, new, s=18 if level == "participant" else 9, alpha=.65 if level == "participant" else .35, color="#087e8b")
            if len(local):
                lo, hi = min(old.min(), new.min()), max(old.max(), new.max())
                ax.plot([lo, hi], [lo, hi], "--", color="#737d86", lw=1)
            ax.set(xlabel="Previous "+labels[metric], ylabel="New "+labels[metric], title=f"{labels[metric]} · n={len(local)}")
            ax.grid(alpha=.15)
        fig.suptitle(f"{level.capitalize()} comparison · previous summary versus new paper summary", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, .96])
        fig.savefig(output/f"{level}_comparison.png", dpi=170)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, level in enumerate(("participant", "night")):
        for col, metric in enumerate(("rmssd", "mean_hr")):
            ax = axes[row, col]
            for policy, color, label in (("pipeline", "#087e8b", "Actual summary rules"),
                                          ("same_median", "#cf6438", "Medians in both methods")):
                frame = frames[(level, policy, "all_available_nights")]
                delta = frame.loc[frame[f"paired_{metric}"], f"delta_{metric}"].dropna().sort_values()
                ax.step(delta, np.arange(1, len(delta)+1)/max(1, len(delta)), where="post", color=color, label=label)
            ax.axvline(0, color="#7c8691", lw=.8, ls="--")
            ax.set(xlabel="New minus previous "+labels[metric], ylabel="Cumulative fraction", title=f"{level.capitalize()} changes")
            ax.grid(alpha=.15)
            if row == 0 and col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output/"difference_distributions.png", dpi=170)
    for row, level in enumerate(("participant", "night")):
        for col, metric in enumerate(("rmssd", "mean_hr")):
            values = pd.concat([frames[(level, policy, "all_available_nights")].loc[
                lambda f: f[f"paired_{metric}"], f"delta_{metric}"] for policy in ("pipeline", "same_median")]).dropna()
            if len(values):
                low, high = values.quantile([.05, .95])
                padding = max((high-low)*.05, .05)
                axes[row, col].set_xlim(low-padding, high+padding)
    fig.suptitle("Central 90% horizontal range · all observations remain in cumulative fractions; full range in companion plot", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, .96])
    fig.savefig(output/"difference_distributions_central.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    root, output = args.run_root.resolve(), args.report_dir.resolve()
    manifest = json.loads((root/"run_manifest.json").read_text())
    if not manifest.get("complete") and not args.allow_partial:
        raise ValueError("Extraction is incomplete; use --allow-partial only for an explicitly labelled interim report")
    output.mkdir(parents=True, exist_ok=True)
    inventory = manifest["inventory"]
    config = {"sensor": "Empatica", "subdir": "hrv"}
    rows, thresholds = [], []
    for subject in inventory["subjects"]:
        local, threshold = night_rows(subject, root, inventory["visit"], **config)
        rows.extend(local)
        if len(threshold):
            thresholds.append(threshold)
    nightly = pd.DataFrame(rows)
    nightly.to_csv(output/"night_summary_components.csv", index=False)
    nightly.loc[nightly.new_window_status.ne("retained_windows")].to_csv(output/"nights_without_new_values.csv", index=False)
    if thresholds:
        pd.concat(thresholds, ignore_index=True).to_csv(output/"previous_outlier_thresholds.csv", index=False)
    subjects = [s["participant"] for s in inventory["subjects"]]
    frames, statistics = {}, []
    for policy in POLICIES:
        night = make_night_comparison(nightly, policy)
        frames[("night", policy, "all_available_nights")] = night
        name = "night_differences.csv" if policy == "pipeline" else f"night_differences_{policy}.csv"
        night.to_csv(output/name, index=False)
        statistics.extend(distribution_summary(night, level="night", policy=policy, scope="all_available_nights"))
        for matched in (False, True):
            participant = make_participant_comparison(nightly, subjects, inventory["visit"], policy, matched_nights=matched)
            scope = "matched_valid_nights" if matched else "all_available_nights"
            frames[("participant", policy, scope)] = participant
            suffix = ("_"+policy if policy != "pipeline" else "")+("_matched_nights" if matched else "")
            participant.to_csv(output/("participant_differences"+suffix+".csv"), index=False)
            statistics.extend(distribution_summary(participant, level="participant", policy=policy, scope=scope))
    pd.DataFrame(statistics).to_csv(output/"cohort_difference_summary.csv", index=False)
    for level in ("participant", "night"):
        frame = frames[(level, "pipeline", "all_available_nights")]
        largest = []
        for metric in METRICS:
            local = frame.loc[frame[f"paired_{metric}"]].copy()
            index = local[f"delta_{metric}"].abs().nlargest(20).index
            local = local.loc[index]
            local["ranked_metric"] = metric
            largest.append(local)
        pd.concat(largest, ignore_index=True).to_csv(output/f"largest_{level}_changes.csv", index=False)
    make_plots(frames, output)
    status = pd.read_csv(root/"cohort_status.csv", dtype={"participant": str})
    summary = {"complete_extraction": manifest.get("complete"), "partial_report": not manifest.get("complete"),
               "n_subjects_in_inventory": len(subjects), "n_selected_nights": len(nightly),
               "processing_status_counts": status.status.value_counts().to_dict(),
               "night_status_counts": nightly.processing_status.value_counts().to_dict(),
               "n_nights_with_unresolved_local_samples": int(nightly.unresolved_ppg_timestamp_samples.gt(0).sum()),
               "n_recovered_nights": int(nightly.recovered_night.fillna(False).astype(bool).sum()),
               "n_duplicate_recovery_nights": int(nightly.recovered_source_duplicates.fillna(False).astype(bool).sum()),
               "n_cadence_quarantine_nights": int(nightly.quarantined_cadence.fillna(False).astype(bool).sum()),
               "new_window_status_counts": nightly.new_window_status.value_counts().to_dict(),
               "policies": POLICIES, "primary": "pipeline; all available nights; participant median of nightly estimates with >=3 valid nights per metric",
               "scope_note": "Sensor-output comparison before clinical/manual analysis exclusions; original cohort exports are unchanged",
               "source_run_manifest_sha256": digest(root/"run_manifest.json"),
               "report_script_sha256": digest(__file__), "statistics": statistics}
    (output/"cohort_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (output/"report_manifest.json").write_text(json.dumps({"source_run": str(root),
        "source_run_manifest_sha256": digest(root/"run_manifest.json"), "script_sha256": digest(__file__),
        "outputs": {p.name: digest(p) for p in output.iterdir() if p.is_file() and p.name != "report_manifest.json"}}, indent=2))
    print(json.dumps({k: summary[k] for k in ("n_subjects_in_inventory", "n_selected_nights", "processing_status_counts", "night_status_counts")}, indent=2))


if __name__ == "__main__":
    main()
