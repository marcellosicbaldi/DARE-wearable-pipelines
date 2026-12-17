"""User-run GP/Empatica T0 comparison, isolated from production outputs."""
from dataclasses import asdict, dataclass, field
from dare_wearables.wrist.sleep.time_support import SleepMissingTimeOptions, SLEEP_TIME_SUPPORT_POLICY
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from dare_wearables.aggregation.sleep import SLEEP_WEAR_POLICY, assess_sleep_wear
from dare_wearables.wrist.circadian.empatica import preprocess_empatica_recording
from .classifier import SleepNetOptions
from .pipeline import run_sleep_pipeline_gp_from_preprocessed
from .sleepnet import SleepNetSession
from .sleepnet import SEQUENCE_POLICY
from .sleepnet import compute_sleepnet_from_guider, sleep_bouts
from .sleepnet_worker import SOURCE_TREE_SHA256, WEIGHTS_SHA256

KEYS = ["participant", "visit", "guider_source", "guider_start", "guider_end"]
METRICS = ["tst_min", "waso_min", "spt_duration_min", "sleep_efficiency", "sol_min",
           "n_awakenings", "fragmentation_awakenings_per_hour_tst", "longest_bout_min", "max_wake_gap_min"]


@dataclass(frozen=True)
class ComparisonConfig:
    silver_root: Path
    output_root: Path
    diary_csv_path: Path | None = None
    lb_tib_csv_path: Path | None = None
    recruitment_tracker_path: Path | None = None
    baseline_root: Path | None = None
    participant_ids: tuple[str, ...] = ()
    visit: str = "T0"
    sensor: str = "Empatica"
    timezone: str = "Europe/Rome"
    parquet_engine: str = "fastparquet"
    nonwear_method: str = "empatica_detach"
    min_wear_fraction: float = 0.85
    wear_window: str = "guider"
    min_valid_nights: int = 3
    guider_policy: str = "all"
    sleepnet: SleepNetOptions = field(default_factory=SleepNetOptions)
    missing_time: SleepMissingTimeOptions = field(default_factory=SleepMissingTimeOptions)

    def __post_init__(self):
        if self.visit != "T0" or self.sensor != "Empatica":
            raise ValueError("This comparison notebook currently supports GP/Empatica T0 only.")
        if not 0 <= self.min_wear_fraction <= 1 or self.wear_window not in {"guider", "spt"}:
            raise ValueError("Invalid sleep wear rule.")
        if self.min_valid_nights < 1:
            raise ValueError("min_valid_nights must be positive.")
        if self.guider_policy not in {"all", "diary_then_hdcza"}:
            raise ValueError("guider_policy must be 'all' or 'diary_then_hdcza'.")
        for name in ("silver_root", "output_root", "diary_csv_path", "lb_tib_csv_path", "recruitment_tracker_path", "baseline_root"):
            value = getattr(self, name)
            if value is not None:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    raise ValueError(f"{name} must be absolute.")
                object.__setattr__(self, name, path.resolve())
        object.__setattr__(self, "sleepnet", SleepNetOptions.from_mapping(self.sleepnet))
        object.__setattr__(self, "missing_time", SleepMissingTimeOptions.from_mapping(self.missing_time))
        object.__setattr__(self, "participant_ids", tuple(str(v) for v in self.participant_ids))

    @classmethod
    def from_toml(cls, path):
        import tomllib
        with Path(path).open("rb") as stream:
            return cls(**tomllib.load(stream)["sleepnet_comparison"])


def _json(value):
    return json.dumps(value, default=str, sort_keys=True, indent=2)


def _input_identity(paths):
    return [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p is not None]


def _code_hash():
    # Freeze all processing source, including calibration and wear rules.
    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def inventory(config):
    rows = []
    if not config.silver_root.is_dir():
        raise FileNotFoundError(config.silver_root)
    folders = sorted(p for p in config.silver_root.iterdir() if p.is_dir())
    if config.participant_ids:
        folders = [config.silver_root / subject for subject in config.participant_ids]
    for folder in folders:
        base = folder / config.visit / config.sensor
        if not config.participant_ids and not base.exists():
            continue
        acc, temp = base / "acc.parquet", base / "temp.parquet"
        eligible = acc.is_file() and temp.is_file()
        rows.append(dict(participant=folder.name, visit=config.visit, eligible=eligible,
                         reason="" if eligible else "missing_acc_or_temp", acc=str(acc), temp=str(temp),
                         input_identity=_json(_input_identity([acc, temp])) if eligible else ""))
    return pd.DataFrame(rows, columns=["participant", "visit", "eligible", "reason", "acc", "temp", "input_identity"])


def create_run(config, resume_dir=None):
    config.sleepnet.require_runtime()
    inv = inventory(config)
    if not inv.eligible.any():
        raise ValueError("No eligible T0 Empatica recordings.")
    for path in (config.diary_csv_path, config.lb_tib_csv_path, config.recruitment_tracker_path):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    from dare_wearables.common.time import TIME_POLICY
    manifest = dict(configuration=asdict(config), code_sha256=_code_hash(), time_policy=TIME_POLICY,
                    sleep_time_support_policy=SLEEP_TIME_SUPPORT_POLICY,
                    sleep_wear_policy=SLEEP_WEAR_POLICY,
                    sleepnet_inference_window="vh2015_spt", sleepnet_inference_padding_minutes=0,
                    sleepnet_metrics_basis="scored_epochs",
                    shared_inputs=_input_identity([config.diary_csv_path, config.lb_tib_csv_path, config.recruitment_tracker_path]),
                    source_tree_sha256=SOURCE_TREE_SHA256, weights_sha256=WEIGHTS_SHA256,
                    inventory=inv.to_dict("records"))
    # Normalize tuples/Paths so reloaded manifests compare exactly.
    manifest = json.loads(_json(manifest))
    if resume_dir is not None:
        run_dir = Path(resume_dir).resolve()
        if json.loads((run_dir / "manifest.json").read_text()) != manifest:
            raise ValueError("Resume inputs/configuration/code changed; create a new comparison run.")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = config.output_root / f"run_{stamp}_{uuid.uuid4().hex[:6]}"
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "manifest.json").write_text(_json(manifest))
        inv.to_csv(run_dir / "inventory.csv", index=False)
    return run_dir, inv


def _complete(folder):
    try:
        expected = json.loads((folder / "complete.json").read_text())
        return bool(expected) and all(hashlib.sha256((folder / name).read_bytes()).hexdigest() == value
                                      for name, value in expected.items())
    except (OSError, ValueError, TypeError):
        return False


def _nightly(result, config, participant):
    table = result["sleep_output_all_df"].copy()
    if table.empty:
        return pd.DataFrame(columns=KEYS + ["eligible"] + METRICS)
    info = result["info"]
    table = assess_sleep_wear(table, result["nonwear_df"],
                             unknown_df=result.get("unknown_support_df"),
                             recording_start=pd.Timestamp(info["start_time"]),
                             recording_end=pd.Timestamp(info["end_time"]) + pd.Timedelta(seconds=1 / info["accel_freq_hz"]),
                             min_wear_fraction=config.min_wear_fraction, wear_window=config.wear_window)
    table["participant"], table["visit"] = participant, config.visit
    available = table.get("sleep_metrics_available", table.get("sleep_metrics_complete", table.spt_found))
    table["eligible"] = table.spt_found & table.sleep_wear_valid & available.fillna(False).astype(bool)
    for column, target in [("TST", "tst_min"), ("WASO", "waso_min"), ("spt_dur", "spt_duration_min"),
                           ("longest_bout", "longest_bout_min"), ("max_wake_gap", "max_wake_gap_min")]:
        values = table[column] if column in table else pd.Series(pd.NaT, index=table.index, dtype="timedelta64[ns]")
        table[target] = pd.to_timedelta(values, errors="coerce").dt.total_seconds() / 60
    table["sol_min"] = (pd.to_datetime(table.spt_start, utc=True) - pd.to_datetime(table.guider_start, utc=True)).dt.total_seconds() / 60
    for column in METRICS:
        if column not in table:
            table[column] = np.nan
    return table


def recompute_saved_subject_metrics(run_dir, participant):
    """Recalculate metrics from verified saved labels; no inference or writes.

    Preserve the saved run's inference context and guider provenance. This
    also supports historical runs that used shared predictions for all guiders.
    """
    run_dir, participant = Path(run_dir), str(participant)
    folder = run_dir / "subjects" / participant
    if not _complete(folder):
        raise ValueError(f"No verified completed outputs for participant {participant}.")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = ComparisonConfig(**manifest["configuration"])
    original = pd.read_csv(folder / "vh2015/sleep_output_all_guiders.csv")
    nonwear = pd.read_csv(folder / "sleepnet/sleep_nonwear_windows.csv")
    for column in ("start", "end"):
        nonwear[column] = pd.to_datetime(nonwear[column], format="mixed")
    tables = []
    for source, guider in original.groupby("guider_source", sort=False):
        token = source.lower().replace(" ", "_")
        path = folder / "sleepnet" / f"sleep_sleepnet_epochs_{token}.csv"
        if not path.exists():
            path = folder / "sleepnet/sleep_sleepnet_epochs.csv"
        epochs = pd.read_csv(path)
        for column in ("start", "end"):
            epochs[column] = pd.to_datetime(epochs[column], format="mixed")
        bouts = sleep_bouts(epochs)
        anchors = bouts.loc[bouts.duration >= pd.Timedelta(minutes=config.sleepnet.boundary_min_minutes)]
        for column in ("guider_start", "guider_end"):
            guider[column] = pd.to_datetime(guider[column], format="mixed")
        result, _, _ = compute_sleepnet_from_guider(
            guider, anchors, epochs, nonwear, guider_start_col="guider_start", guider_end_col="guider_end",
            sib_assignment_mode="contained" if source == "lower_back_tib" else "overlap")
        result["guider_source"], result["sleep_wake_algorithm"] = source, "sleepnet"
        tables.append(result)
    info = pd.read_csv(folder / "sleepnet/recording_info.csv").iloc[0].to_dict()
    unknown_path = folder / "sleepnet/sleep_unknown_time.csv"
    sn = _nightly(dict(sleep_output_all_df=pd.concat(tables, ignore_index=True),
                      nonwear_df=nonwear, info=info,
                      unknown_support_df=pd.read_csv(unknown_path) if unknown_path.is_file() else None),
                  config, participant)
    vh = pd.read_csv(folder / "vh2015_nightly.csv", dtype={"participant": str})
    return dict(nightly=pd.concat([vh.assign(algorithm="vh2015"), sn.assign(algorithm="sleepnet")], ignore_index=True),
                paired=pair_nights(vh, sn),
                inference_window=manifest.get("sleepnet_inference_window", "historical_shared_context"))


def run_comparison(config, run_dir, participants=None):
    """Called only by user-run notebook cells. Reuse verified participant outputs."""
    run_dir, inv = create_run(config, resume_dir=run_dir)
    planned = inv.loc[inv.eligible].copy()
    if participants is not None:
        requested = set(map(str, participants))
        if missing := requested.difference(planned.participant):
            raise ValueError(f"Requested participants absent/ineligible: {sorted(missing)}")
        planned = planned.loc[planned.participant.isin(requested)]
    pending = [row for row in planned.itertuples(index=False) if not _complete(run_dir / "subjects" / row.participant)]
    failures = []
    if pending:
        with SleepNetSession(config.sleepnet, run_dir / "worker.log") as session:
            (run_dir / "runtime.json").write_text(_json(dict(session.report, sequence_policy=SEQUENCE_POLICY,
                                                           inference_padding_minutes=0)))
            for row in pending:
                folder = run_dir / "subjects" / row.participant
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "complete.json").unlink(missing_ok=True)
                try:
                    if _json(_input_identity([Path(row.acc), Path(row.temp)])) != row.input_identity:
                        raise ValueError("Source recording changed since inventory.")
                    prepared = preprocess_empatica_recording(Path(row.acc), Path(row.temp),
                        recruitment_tracker_path=config.recruitment_tracker_path,
                        parquet_engine=config.parquet_engine, nonwear_method=config.nonwear_method)
                    for algorithm in ("vh2015", "sleepnet"):
                        shared = {key: prepared[key] for key in ("calibrated_df", "acc_df", "temp_df", "info", "nonwear_df")}
                        result = run_sleep_pipeline_gp_from_preprocessed(**shared, participant=row.participant,
                            visit=config.visit, timezone=config.timezone, diary_csv_path=config.diary_csv_path,
                            lb_tib_csv_path=config.lb_tib_csv_path, sleep_wake_algorithm=algorithm,
                            guider_policy=config.guider_policy,
                            missing_time_options=config.missing_time,
                            sleepnet_options=config.sleepnet, sleepnet_session=session,
                            return_epoch_outputs=True, save_folder=folder / algorithm)
                        _nightly(result, config, row.participant).to_csv(folder / f"{algorithm}_nightly.csv", index=False)
                        del result
                    del prepared
                    outputs = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in folder.rglob("*") if p.is_file() and p.name != "complete.json"}
                    (folder / "complete.json").write_text(_json(outputs))
                    print(f"{row.participant}: completed both classifiers", flush=True)
                except Exception as exc:
                    failures.append(dict(participant=row.participant, error=f"{type(exc).__name__}: {exc}"))
                    print(f"{row.participant}: failed — {exc}", flush=True)
    previous_path = run_dir / "processing_failures.csv"
    previous = pd.read_csv(previous_path, dtype={"participant": str}) if previous_path.exists() else pd.DataFrame(columns=["participant", "error"])
    previous = previous.loc[~previous.participant.isin(planned.participant)]
    pd.concat([previous, pd.DataFrame(failures)], ignore_index=True).to_csv(previous_path, index=False)
    return build_reports(run_dir, min_valid_nights=config.min_valid_nights)


def pair_nights(vh, sn):
    """Outer pairing keeps missing/unusable nights visible; differences use paired QC."""
    for frame in (vh, sn):
        for column in ("spt_start", "spt_end"):
            if column not in frame:
                frame[column] = pd.NaT
        for column in ("guider_start", "guider_end", "spt_start", "spt_end"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column], format="mixed", errors="coerce")
        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate participant/guider windows cannot be paired.")
    paired = vh.merge(sn, on=KEYS, how="outer", suffixes=("_vh2015", "_sleepnet"), indicator=True, validate="one_to_one")
    paired["paired_eligible"] = (paired["eligible_vh2015"].eq(True) & paired["eligible_sleepnet"].eq(True))
    for metric in METRICS:
        paired[f"delta_{metric}"] = (pd.to_numeric(paired[f"{metric}_sleepnet"], errors="coerce")
                                      - pd.to_numeric(paired[f"{metric}_vh2015"], errors="coerce")).where(paired.paired_eligible)
    for boundary in ("spt_start", "spt_end"):
        paired[f"delta_{boundary}_min"] = ((paired[f"{boundary}_sleepnet"] - paired[f"{boundary}_vh2015"]).dt.total_seconds() / 60).where(paired.paired_eligible)
    return paired


def build_reports(run_dir, *, min_valid_nights=3):
    run_dir = Path(run_dir)
    frames = {name: [] for name in ("vh2015", "sleepnet")}
    subjects = run_dir / "subjects"
    for folder in sorted(subjects.iterdir()) if subjects.exists() else []:
        if _complete(folder):
            for algorithm in frames:
                frames[algorithm].append(pd.read_csv(folder / f"{algorithm}_nightly.csv", dtype={"participant": str}))
    if not frames["vh2015"]:
        for name in ("nightly", "paired_nights", "participant_differences", "difference_summary", "saved_baseline_check"):
            (run_dir / f"{name}.csv").unlink(missing_ok=True)
        return dict(nightly=pd.DataFrame(), paired=pd.DataFrame(), participants=pd.DataFrame(), summary=pd.DataFrame())
    vh, sn = [pd.concat(frames[name], ignore_index=True) for name in frames]
    reports = summarize_nightly(vh, sn, min_valid_nights=min_valid_nights)
    for key, name in [("nightly", "nightly"), ("paired", "paired_nights"),
                      ("participants", "participant_differences"), ("summary", "difference_summary")]:
        reports[key].to_csv(run_dir / f"{name}.csv", index=False)
    return reports


def summarize_nightly(vh, sn, *, min_valid_nights=3):
    """Build paired and participant summaries in memory; no filesystem writes."""
    paired = pair_nights(vh, sn)
    nightly = pd.concat([vh.assign(algorithm="vh2015"), sn.assign(algorithm="sleepnet")], ignore_index=True)
    deltas = [c for c in paired if c.startswith("delta_")]
    valid = paired.loc[paired.paired_eligible]
    participants = valid.groupby(["participant", "visit", "guider_source"])[deltas].agg(["mean", "median"])
    participants.columns = [f"{metric}_{method}" for metric, method in participants.columns]
    participants["n_paired_nights"] = valid.groupby(["participant", "visit", "guider_source"]).size()
    participants["meets_night_minimum"] = participants.n_paired_nights.ge(min_valid_nights)
    participants.loc[~participants.meets_night_minimum, [c for c in participants if c.startswith("delta_")]] = np.nan
    participants = participants.reset_index()
    rows = []
    for source, group in paired.groupby("guider_source"):
        for metric in deltas:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            rows.append(dict(guider_source=source, metric=metric, n_windows=len(group), n_pairs=len(values),
                             mean_difference=values.mean(), median_difference=values.median(),
                             mean_absolute_difference=values.abs().mean()))
    summary = pd.DataFrame(rows)
    return dict(nightly=nightly, paired=paired, participants=participants, summary=summary)


def compare_saved_baseline(config, run_dir):
    """Read-only numeric/timing regression check against previously saved VH2015."""
    if config.baseline_root is None:
        return pd.DataFrame()
    rows = []
    for folder in sorted((Path(run_dir) / "subjects").iterdir()):
        if not _complete(folder):
            continue
        old_path = config.baseline_root / folder.name / config.visit / config.sensor / "sleep_circadian/sleep_output_all_guiders.csv"
        fresh_path = folder / "vh2015/sleep_output_all_guiders.csv"
        if not old_path.exists():
            rows.append(dict(participant=folder.name, status="saved_baseline_missing"))
            continue
        old, fresh = pd.read_csv(old_path), pd.read_csv(fresh_path)
        try:
            # Compare legacy outputs after harmless CSV numeric round trips.
            pd.testing.assert_frame_equal(old, fresh, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10)
            rows.append(dict(participant=folder.name, status="matches_saved_baseline"))
        except AssertionError:
            rows.append(dict(participant=folder.name, status="differs_from_saved_baseline"))
    report = pd.DataFrame(rows)
    report.to_csv(Path(run_dir) / "saved_baseline_check.csv", index=False)
    return report
