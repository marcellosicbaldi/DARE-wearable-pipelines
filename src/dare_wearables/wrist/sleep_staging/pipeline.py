"""Resumable diary-night processing with one persistent inference worker."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import select
import socket
import subprocess
from tempfile import TemporaryDirectory
import uuid

import numpy as np
import pandas as pd

from dare_wearables.common.output_state import OutputRun, signature
from .diary import subject_token
from .ppg import load_ppg_window, prepare_ppg, PROBABILITY_COLUMNS, STAGES, validate_probabilities
from .wav2sleep_worker import digest


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, default=str, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


class WorkerUnavailable(RuntimeError):
    """A transport failure ends the batch so responses cannot shift across jobs."""


class InferenceWorker:
    """Use an explicitly configured interpreter, without installing into its env."""
    def __init__(self, settings, log_path):
        self.closed = False
        self.log = Path(log_path).open("a")
        command = [str(settings["inference_python"]), "-u", str(Path(__file__).with_name("wav2sleep_worker.py")),
                   "--model-dir", str(settings["model_dir"]), "--device", settings["device"],
                   "--threads", str(settings["threads"]), "--seed", str(settings["seed"])]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True, bufsize=1)
            self.report = self._read()["report"]
        except BaseException:
            self.close()
            raise

    def _read(self):
        if not select.select([self.process.stdout], [], [], 600)[0]:
            raise WorkerUnavailable("Inference worker timed out; inspect worker.log and resume.")
        line = self.process.stdout.readline()
        if not line:
            raise WorkerUnavailable("Inference worker exited; inspect worker.log and resume.")
        try:
            response = json.loads(line)
        except ValueError as exc:
            raise WorkerUnavailable("Invalid worker protocol; inspect worker.log.") from exc
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "Inference worker failed; inspect worker.log."))
        return response

    def infer(self, input_path, output_path, n_epochs):
        if self.closed:
            raise WorkerUnavailable("Inference worker is closed; resume this run.")
        request = dict(input_path=str(input_path), output_path=str(output_path), n_epochs=n_epochs)
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            return self._read()
        except (OSError, WorkerUnavailable) as exc:
            self.close()
            raise WorkerUnavailable(f"Worker transport failed; inspect worker.log and resume: {exc}") from exc

    def close(self):
        if self.closed:
            return
        self.closed = True
        process = getattr(self, "process", None)
        if process is not None:
            try:
                if process.poll() is None:
                    process.stdin.write('{"command":"close"}\n')
                    process.stdin.flush()
                    process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
            finally:
                for stream in (process.stdin, process.stdout):
                    try:
                        stream.close()
                    except OSError:
                        pass
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@contextmanager
def run_lock(run_dir):
    path = run_dir / ".run.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("This run is locked. Check the recorded PID/host before removing .run.lock.") from exc
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname()), stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def environment_report():
    import sys
    return dict(python=sys.version, executable=sys.executable,
                packages={d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]})


def preflight(settings, *, worker_factory=InferenceWorker):
    for name in ("input_root", "diary_csv_path", "inference_python", "model_dir"):
        if not Path(settings[name]).exists():
            raise FileNotFoundError(f"Missing configured {name}: {settings[name]}")
    with TemporaryDirectory(prefix="wav2sleep-check-") as temporary:
        with worker_factory(settings, Path(temporary) / "worker.log") as worker:
            return dict(notebook=environment_report(), inference=worker.report)


@dataclass
class RunResult:
    run_dir: Path
    inventory: pd.DataFrame
    summary: pd.DataFrame

    def load_predictions(self, subject=None, visit=None):
        selected = self.inventory.loc[self.inventory.eligible].copy()
        if subject is not None:
            selected = selected.loc[selected.subject == subject_token(subject)]
        if visit is not None:
            selected = selected.loc[selected.visit == visit]
        frames = []
        manifest = json.loads((self.run_dir / "manifest.json").read_text())
        if digest(manifest["config"]["diary_csv_path"]) != manifest["diary_sha256"]:
            raise ValueError("Diary changed since this run; use the matching source or a new run.")
        if manifest.get("tracker_sha256") is not None:
            if digest(manifest["config"]["recruitment_tracker_path"]) != manifest["tracker_sha256"]:
                raise ValueError("Recruitment tracker changed since this run; use its matching source or a new run.")
        if any(not Path(path).is_file() or digest(path) != expected for path, expected in manifest["source_hashes"].items()):
            raise ValueError("Processing source changed since this run; use its matching source or a new run.")
        for row in selected.itertuples(index=False):
            folder = self.run_dir / "subjects" / row.subject / row.visit / row.night_id
            predictions, qc = folder / "predictions.parquet", folder / "qc.json"
            marker = OutputRun(folder / "complete.json", [predictions, qc])
            key = signature({"run_signature": manifest["run_signature"], "night_id": row.night_id}, [row.ppg_path])
            if marker.reusable(key):
                frames.append(pd.read_parquet(predictions))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run_batch(inventory, settings, *, run_dir=None, participants=None, source_files=(),
              worker_factory=InferenceWorker, progress=print):
    """Run eligible diary nights; preserve reasons for every nonprocessed row.

    Resume requires identical config, diary contents, pipeline source, package
    versions, model hashes and PPG stat identities. A different plan needs a new
    directory. Individual output hashes are checked before reuse.
    """
    output_root = Path(settings["output_root"]).resolve()
    if run_dir is None:
        label = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        run_dir = output_root / label
    run_dir = Path(run_dir).expanduser().resolve()
    if run_dir == output_root or not run_dir.is_relative_to(output_root):
        raise ValueError("run_dir must be a child directory of the configured output_root.")
    selected = inventory.loc[inventory.eligible].copy()
    if participants is not None:
        wanted = {subject_token(p) for p in participants}
        unknown = wanted - set(selected.subject)
        if unknown:
            raise ValueError(f"Selected participants have no eligible diary/PPG nights: {sorted(unknown)}")
        selected = selected.loc[selected.subject.isin(wanted)]
    if selected.empty:
        raise ValueError("No eligible diary/PPG nights in the requested selection.")
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir), worker_factory(settings, run_dir / "worker.log") as worker:
        sources = sorted(set(Path(__file__).parent.glob("*.py")) | {Path(p) for p in source_files})
        code = {str(p): digest(p) for p in sources}
        input_paths = sorted(set(inventory.loc[inventory.eligible, "ppg_path"]))
        identities = {p: dict(size=Path(p).stat().st_size, mtime_ns=Path(p).stat().st_mtime_ns) for p in input_paths}
        manifest = dict(schema_version=1, config=settings, source_hashes=code,
                        diary_sha256=digest(settings["diary_csv_path"]), ppg_identities=identities,
                        tracker_sha256=digest(settings["recruitment_tracker_path"]) if settings.get("recruitment_tracker_path") else None,
                        notebook_environment=environment_report(), inference_environment=worker.report,
                        epoch_seconds=30, epoch_origin="exact diary_start on UTC elapsed timeline",
                        continuity="split nonfinite samples and off-cadence intervals; no gap imputation",
                        edge_policy="only full 30-second epochs; retain incomplete diary tails as missing",
                        long_window_policy="pad to max(10, ceil(segment_hours)); never truncate valid diary windows")
        # Include the full inventory plan, not just the pilot selection.
        manifest["inventory_signature"] = signature(inventory.fillna("").astype(str).to_dict("records"), [])
        run_signature = signature(manifest, [])
        manifest["run_signature"] = run_signature
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            if previous.get("run_signature") != run_signature:
                raise ValueError("Run provenance changed. Choose a new run directory; existing results are preserved.")
        else:
            write_json(manifest_path, manifest)
        inventory.to_csv(run_dir / "inventory.csv", index=False)
        summaries = {item["night_id"]: item for item in _summarize(inventory, run_dir).to_dict("records")}
        for number, row in enumerate(selected.itertuples(index=False), 1):
            folder = run_dir / "subjects" / row.subject / row.visit / row.night_id
            folder.mkdir(parents=True, exist_ok=True)
            prediction_path, qc_path = folder / "predictions.parquet", folder / "qc.json"
            marker = OutputRun(folder / "complete.json", [prediction_path, qc_path])
            key = signature({"run_signature": run_signature, "night_id": row.night_id}, [row.ppg_path])
            if marker.reusable(key):
                progress(f"[{number}/{len(selected)}] {row.subject} {row.night_id}: reused")
                continue
            marker.clear()
            try:
                # Verify inputs did not change while the batch was running.
                stat = Path(row.ppg_path).stat()
                if identities[row.ppg_path] != dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns):
                    raise ValueError("PPG input changed during this run.")
                analysis_start = getattr(row, "analysis_start", row.diary_start)
                analysis_end = getattr(row, "analysis_end", row.diary_end)
                if settings.get("recruitment_tracker_path"):
                    from dare_wearables.wrist.data_io.recording_window import recording_window
                    acc_path = Path(row.ppg_path).with_name("acc.parquet")
                    current = recording_window(acc_path, settings["recruitment_tracker_path"], subject=row.subject, visit=row.visit)
                    if (json.dumps(current.to_dict(), sort_keys=True) != row.protocol_window
                            or signature({}, [acc_path]) != row.protocol_acc_identity):
                        raise ValueError("Protocol window source changed during this run.")
                frame = load_ppg_window(row.ppg_path, analysis_start, analysis_end,
                                        timezone=settings["ppg_timezone"], column=settings["ppg_column"])
                epochs, segments, qc = prepare_ppg(frame, row.diary_start, row.diary_end,
                                                  sampling_hz=settings["sampling_hz"],
                                                  min_segment_minutes=settings["min_segment_minutes"])
                qc["segments"] = []
                with TemporaryDirectory(prefix="night-", dir=run_dir) as temporary:
                    input_file, output_file = Path(temporary) / "input.parquet", Path(temporary) / "output.parquet"
                    for segment in segments:
                        segment.waveform.to_parquet(input_file)
                        report = worker.infer(input_file, output_file, segment.n_epochs)
                        probabilities = validate_probabilities(pd.read_parquet(output_file)[PROBABILITY_COLUMNS], segment.n_epochs)
                        indices = slice(segment.first_epoch, segment.first_epoch + segment.n_epochs - 1)
                        epochs.loc[indices, PROBABILITY_COLUMNS] = probabilities
                        epochs.loc[indices, "predicted_stage"] = np.asarray(STAGES)[probabilities.argmax(axis=1)]
                        epochs.loc[indices, "status"] = "predicted"
                        qc["segments"].append(dict(first_epoch=segment.first_epoch, **report))
                for name in ("subject", "visit", "night_id", "diary_start", "diary_end"):
                    value = getattr(row, name)
                    epochs[name] = pd.Timestamp(value).tz_convert("UTC") if name.startswith("diary_") else value
                if settings.get("recruitment_tracker_path"):
                    epochs = epochs.loc[(epochs.epoch_end > analysis_start) & (epochs.epoch_start < analysis_end)].copy()
                    epochs["epoch_start"] = epochs.epoch_start.clip(lower=analysis_start)
                    epochs["epoch_end"] = epochs.epoch_end.clip(upper=analysis_end)
                    epochs["epoch_seconds"] = (epochs.epoch_end-epochs.epoch_start).dt.total_seconds()
                    epochs.loc[epochs.epoch_seconds < 30, "status"] = "partial_protocol_epoch"
                    qc["recording_window"] = json.loads(row.protocol_window)
                n_predicted = int(epochs.status.eq("predicted").sum())
                qc.update(status="completed" if n_predicted else "no_usable_ppg", n_epochs=len(epochs),
                          predicted_epochs=n_predicted, predicted_minutes=n_predicted / 2,
                          prediction_coverage_fraction=n_predicted*30 / (row.duration_hours*3600),
                          predicted_sleep_minutes=float((epochs.predicted_stage.notna() & epochs.predicted_stage.ne("Wake")).sum()/2),
                          stage_minutes={stage: float(epochs.predicted_stage.eq(stage).sum()/2) for stage in STAGES})
                temp_predictions = prediction_path.with_suffix(".tmp.parquet")
                epochs.to_parquet(temp_predictions, index=False)
                temp_predictions.replace(prediction_path)
                write_json(qc_path, qc)
                marker.complete(key)
                progress(f"[{number}/{len(selected)}] {row.subject} {row.night_id}: {qc['status']}, {n_predicted} epochs")
            except Exception as exc:
                marker.clear()
                write_json(qc_path, dict(status="error", error=f"{type(exc).__name__}: {exc}"))
                progress(f"[{number}/{len(selected)}] {row.subject} {row.night_id}: error (see qc.json)")
                if isinstance(exc, WorkerUnavailable):
                    break
            finally:
                summaries[row.night_id] = _summary_row(row, run_dir)
                pd.DataFrame(summaries.values()).to_csv(run_dir / "night_summary.csv", index=False)
        summary = pd.DataFrame(summaries.values())
        summary.to_csv(run_dir / "night_summary.csv", index=False)
        write_json(run_dir / "run_status.json", dict(status_counts=summary.status.value_counts().to_dict(),
                                                     updated_at=datetime.now(timezone.utc).isoformat()))
    return RunResult(run_dir, inventory, summary)


def _summarize(inventory, run_dir):
    return pd.DataFrame([_summary_row(row, run_dir) for row in inventory.itertuples(index=False)])


def _summary_row(row, run_dir):
    item = dict(subject=row.subject, visit=row.visit, night_id=row.night_id,
                diary_start=row.diary_start, diary_end=row.diary_end, extended_length=row.extended_length,
                status="not_run" if row.eligible else row.reason)
    if row.eligible:
        path = run_dir / "subjects" / row.subject / row.visit / row.night_id / "qc.json"
        if path.exists():
            try:
                qc = json.loads(path.read_text())
                if not isinstance(qc, dict):
                    raise ValueError("Invalid saved QC.")
            except (OSError, ValueError):
                item["status"] = "invalid_saved_output"
                return item
            item.update({k: v for k, v in qc.items() if k not in {"segments", "stage_minutes"}})
            item.update({f"{k.lower()}_minutes": v for k, v in qc.get("stage_minutes", {}).items()})
    return item
