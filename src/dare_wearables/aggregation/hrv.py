"""Production HRV: accepted ACC+SQA windows, nightly means, participant medians.

No trimming by metric value is applied. Historical comparisons have their own
frozen reference in visualization.hrv_legacy and cannot change these summaries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dare_wearables.aggregation.minimum_data import HRV_METRICS, apply_minimum_observations
from dare_wearables.wrist.heart_rate_variability.config import DEFAULT_METHOD

DEFAULT_SILVER_ROOT = Path("~/dare-data/silver_hrv_acc_sqa/production").expanduser()
DEFAULT_VISIT = "T0"
DEFAULT_HRV_SUBDIR = Path("Empatica") / "hrv"
DEFAULT_HRV_FILENAME = "hrv_night.csv"
COUNT_COLUMNS = ["hrv_n_valid_nights", "hrv_n_windows", *[
    f"hrv_{metric}_n_valid_nights" for metric in HRV_METRICS]]


def _discover_hrv_files(silver_root, *, visit, hrv_subdir, hrv_filename):
    pattern = str(Path("*") / visit / hrv_subdir / hrv_filename)
    # Derive the participant from the supplied relative path, including custom subdirs.
    return [(path.relative_to(silver_root).parts[0], path)
            for path in sorted(silver_root.glob(pattern))]


def _accepted_metrics(frame):
    out = frame.copy()
    if "retained" in out:
        retained = out.retained.astype(str).str.lower().isin(("true", "1"))
        out = out.loc[retained].copy()
    for metric in HRV_METRICS:
        values = pd.to_numeric(out.get(metric, pd.Series(index=out.index, dtype=float)), errors="coerce")
        out[metric] = values.where(np.isfinite(values))
    return out


def aggregate_hrv_windows(windows: pd.DataFrame, *, visit=DEFAULT_VISIT) -> pd.DataFrame:
    """Mean accepted windows within nights; median nights with >=3 per metric.

    One finite accepted window is enough for a nightly value. Zero RMSSD/PIP
    and extreme finite estimates remain unchanged; window quality is upstream.
    """
    columns = ["subject", "visit", *COUNT_COLUMNS, *[f"hrv_{m}" for m in HRV_METRICS]]
    if windows.empty or not {"subject", "day"}.issubset(windows):
        return pd.DataFrame(columns=columns)
    subjects = pd.Index(windows.subject.astype(str).unique(), name="subject")
    accepted = _accepted_metrics(windows)
    accepted["subject"] = accepted.subject.astype(str)
    per_night = accepted.groupby(["subject", "day"], sort=True)[list(HRV_METRICS)].mean()
    out = per_night.groupby("subject").median().rename(columns=lambda c: f"hrv_{c}").reindex(subjects)
    out["visit"] = str(visit)
    any_metric = per_night.notna().any(axis=1)
    out["hrv_n_valid_nights"] = any_metric.groupby("subject").sum().reindex(subjects, fill_value=0)
    out["hrv_n_windows"] = accepted.groupby("subject").size().reindex(subjects, fill_value=0)
    counts = per_night.groupby("subject").count().reindex(subjects, fill_value=0)
    for metric in HRV_METRICS:
        out[f"hrv_{metric}_n_valid_nights"] = counts[metric]
    out[COUNT_COLUMNS] = out[COUNT_COLUMNS].astype(int)
    return apply_minimum_observations(out.reset_index()[columns])


def load_hrv_windows(silver_root=DEFAULT_SILVER_ROOT, *, visit=DEFAULT_VISIT,
                     hrv_subdir=DEFAULT_HRV_SUBDIR, hrv_filename=DEFAULT_HRV_FILENAME):
    """Require ACC+SQA output columns; never silently aggregate legacy windows."""
    root = Path(silver_root).expanduser()
    files = _discover_hrv_files(root, visit=visit, hrv_subdir=Path(hrv_subdir), hrv_filename=hrv_filename)
    frames = []
    for subject, path in files:
        frame = pd.read_csv(path)
        required = {"day", "retained", "quality_pass", "metrics_valid", "window_length_s", *HRV_METRICS}
        if not required.issubset(frame):
            raise ValueError(f"{path}: expected production ACC+SQA windows. "
                             "Use the new HRV silver root (--hrv-silver-root for overall aggregation).")
        for flag in ("retained", "quality_pass", "metrics_valid"):
            if not frame[flag].astype(str).str.lower().isin(("true", "1")).all():
                raise ValueError(f"{path}: accepted-window export contains {flag}=False or unknown.")
        if not pd.to_numeric(frame.window_length_s, errors="coerce").eq(300).all():
            raise ValueError(f"{path}: production HRV requires exact five-minute windows.")
        if "participant" in frame and not frame.participant.astype(str).str.lstrip("0").eq(subject.lstrip("0")).all():
            raise ValueError(f"{path}: participant does not match its folder.")
        frame["subject"] = subject
        if len(frame):
            frames.append(frame[["subject", "day", "retained", *HRV_METRICS]])
    windows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return windows, [subject for subject, _ in files]


def aggregate_hrv(silver_root=DEFAULT_SILVER_ROOT, *, visit=DEFAULT_VISIT,
                  hrv_subdir=DEFAULT_HRV_SUBDIR, hrv_filename=DEFAULT_HRV_FILENAME):
    windows, subjects = load_hrv_windows(silver_root, visit=visit, hrv_subdir=hrv_subdir,
                                        hrv_filename=hrv_filename)
    out = aggregate_hrv_windows(windows, visit=visit).set_index("subject").reindex(subjects)
    out.index.name = "subject"
    out["visit"] = str(visit)
    out[COUNT_COLUMNS] = out[COUNT_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    return out.reset_index()


def write_hrv_exports(silver_root=DEFAULT_SILVER_ROOT, *, visit=DEFAULT_VISIT, output_dir=None,
                      hrv_subdir=DEFAULT_HRV_SUBDIR, hrv_filename=DEFAULT_HRV_FILENAME):
    root = Path(silver_root).expanduser()
    target = Path(output_dir).expanduser() if output_dir is not None else root / "aggregation"
    subject_df = aggregate_hrv(root, visit=visit, hrv_subdir=hrv_subdir, hrv_filename=hrv_filename)
    target.mkdir(parents=True, exist_ok=True)
    paths = {"subject_median": target / f"hrv_{visit}_median.csv",
             "provenance": target / f"hrv_{visit}_aggregation.json"}
    subject_df.to_csv(paths["subject_median"], index=False)
    paths["provenance"].write_text(json.dumps({
        "method": DEFAULT_METHOD, "silver_root": str(root.resolve()), "visit": visit,
        "night_summary": "mean of accepted windows", "participant_summary": "median of nightly means",
        "minimum_windows_per_night": 1, "minimum_nights_per_participant_metric": 3,
        "metric_value_trimming": False, "n_participants": len(subject_df),
    }, indent=2) + "\n")
    return {"paths": paths, "subject_median": subject_df}


def build_parser():
    parser = argparse.ArgumentParser(description="Aggregate production ACC+SQA HRV without metric-value trimming.")
    parser.add_argument("--silver-root", default=str(DEFAULT_SILVER_ROOT), help="ACC+SQA HRV silver root.")
    parser.add_argument("--visit", default=DEFAULT_VISIT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--hrv-subdir", default=str(DEFAULT_HRV_SUBDIR))
    parser.add_argument("--hrv-filename", default=DEFAULT_HRV_FILENAME)
    return parser


def main():
    args = build_parser().parse_args()
    result = write_hrv_exports(args.silver_root, visit=args.visit, output_dir=args.output_dir,
                               hrv_subdir=args.hrv_subdir, hrv_filename=args.hrv_filename)
    print(f"Wrote ACC+SQA HRV: {result['paths']['subject_median']} ({len(result['subject_median'])} subjects)")


if __name__ == "__main__":
    main()
