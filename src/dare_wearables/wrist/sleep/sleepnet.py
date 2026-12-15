"""SleepNet inference adapter and boundary-only sustained sleep rule."""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .classifier import SleepNetOptions
from .sleep_functions import compute_sleep_from_guider, sleep_metrics

EPOCH = pd.Timedelta(seconds=30)
SEQUENCE_POLICY = "VH2015-derived SPT, no padding, split at missing data/nonwear"


def _utc(values, timezone):
    index = pd.DatetimeIndex(values)
    if index.tz is None:
        index = index.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    return index.tz_convert("UTC").as_unit("ns")


def sleep_bouts(epochs):
    """All raw sleep runs, with exclusive ends; gaps and unknowns break runs."""
    rows = []
    start = end = None
    previous_window = None
    for row in epochs.itertuples(index=False):
        asleep = pd.notna(row.raw_label) and row.raw_label > 0
        window = getattr(row, "inference_window_id", None)
        window = None if pd.isna(window) else window
        if start is not None and (not asleep or row.start != end or window != previous_window):
            rows.append((start, end, end - start))
            start = end = None
        if asleep:
            if start is None:
                start = row.start
            end = row.end
            previous_window = window
    if start is not None:
        rows.append((start, end, end - start))
    return pd.DataFrame(rows, columns=["start", "end", "duration"])


def prepare_sleepnet_input(calibrated_df, nonwear_df, *, timezone="Europe/Rome"):
    """Resample supported continuous wear to 30 Hz; never bridge missing time.

    One shared UTC 30-second grid covers the recording. This prepares supported
    epochs only; inference context is selected separately from VH2015 SPTs.
    """
    data = calibrated_df.select(["time", "x_cal", "y_cal", "z_cal"]).to_pandas()
    times = _utc(data.time, timezone)
    ns = times.asi8
    values = data[["x_cal", "y_cal", "z_cal"]].to_numpy(dtype=np.float32)
    if len(ns) < 2 or times.hasnans or np.any(np.diff(ns) <= 0):
        raise ValueError("SleepNet requires strictly increasing, unique acceleration timestamps.")
    native_period = float(np.median(np.diff(ns))) / 1e9
    if not 0 < native_period <= 1:
        raise ValueError("Invalid accelerometer sampling cadence.")
    starts = pd.date_range(times[0].floor("30s"), times[-1].floor("30s"), freq="30s")
    epochs = pd.DataFrame({"start": starts, "end": starts + EPOCH, "status": "missing_data"})
    forbidden = np.zeros(len(epochs), dtype=bool)
    sample_wear = np.isfinite(values).all(axis=1)
    if not nonwear_df.empty:
        nw_starts = _utc(nonwear_df.start, timezone)
        nw_ends = _utc(nonwear_df.end, timezone)
        for start, end in zip(nw_starts, nw_ends):
            if pd.isna(start) or pd.isna(end) or end < start:
                raise ValueError("Invalid nonwear interval.")
            forbidden |= (starts < end) & (starts + EPOCH > start)
            sample_wear &= ~((ns >= start.value) & (ns < end.value))
    epochs.loc[forbidden, "status"] = "nonwear"
    epochs["raw_label"] = pd.array([pd.NA] * len(epochs), dtype="Int16")
    epochs["sequence_id"] = pd.array([pd.NA] * len(epochs), dtype="Int32")
    for name in ("p_wake", "p_n1", "p_n2", "p_n3", "p_rem"):
        epochs[name] = np.nan

    valid_indices = np.flatnonzero(sample_wear)
    splits = ((np.diff(valid_indices) != 1)
              | (np.diff(ns[valid_indices]) / 1e9 > native_period * 1.5 + 1e-6))
    boundaries = np.r_[0, np.flatnonzero(splits) + 1, len(valid_indices)]
    tensors, ids, sequence_id = [], [], 0
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if b - a < 2:
            continue
        left, right = valid_indices[a], valid_indices[b - 1] + 1
        first = times[left].ceil("30s")
        # Last resampled point must be supported by an observed native sample.
        count = int(np.floor(((ns[right - 1] - first.value) / 1e9 + 1 / 30 + 1e-6) / 30))
        if count <= 0:
            continue
        positions = starts.get_indexer(pd.date_range(first, periods=count, freq="30s"))
        if (positions < 0).any():
            raise ValueError("SleepNet epoch grid mismatch.")
        relative = (ns[left:right] - first.value) / 1e9
        grid = np.arange(count * 900, dtype=np.float64) / 30
        resampled = np.stack([np.interp(grid, relative, values[left:right, axis]) for axis in range(3)], axis=1)
        wide = resampled.reshape(count, 900, 3).transpose(0, 2, 1).astype(np.float32)
        good = ~forbidden[positions]
        # If a partially overlapping nonwear epoch was removed, also restart
        # temporal context; independent valid runs receive independent PIDs.
        run_edges = np.r_[0, np.flatnonzero(np.diff(good.astype(int))) + 1, count]
        for a, b in zip(run_edges[:-1], run_edges[1:]):
            if not good[a]:
                continue
            sequence_id += 1
            tensors.append(wide[a:b])
            ids.append(np.repeat(sequence_id, b - a))
            epochs.loc[positions[a:b], "status"] = "ready"
            epochs.loc[positions[a:b], "sequence_id"] = sequence_id
    x = np.concatenate(tensors) if tensors else np.empty((0, 3, 900), dtype=np.float32)
    pid = np.concatenate(ids) if ids else np.empty(0, dtype=np.int32)
    return epochs, x, pid


def select_inference_windows(prepared_input, inference_windows, *, timezone="Europe/Rome"):
    """Keep whole original epochs inside each independent, unpadded VH2015 SPT.

    Outside-window epochs remain unscored. Missing/nonwear epochs keep their
    status, and supported sequences restart at both SPT edges and data gaps.
    """
    epochs, x, original_pid = prepared_input
    epochs = epochs.copy()
    windows = inference_windows[["spt_start", "spt_end"]].copy()
    for column in windows:
        windows[column] = _utc(windows[column], timezone)
    if windows.isna().any().any() or (windows.spt_end <= windows.spt_start).any():
        raise ValueError("SleepNet requires valid VH2015 SPT inference windows.")
    windows = windows.drop_duplicates().sort_values("spt_start").reset_index(drop=True)
    if len(windows) > 1 and (windows.spt_start.iloc[1:].to_numpy() < windows.spt_end.iloc[:-1].to_numpy()).any():
        raise ValueError("VH2015 SPT inference windows must not overlap.")
    ready_positions = np.flatnonzero(epochs.status.eq("ready"))
    if len(ready_positions) != len(x) or len(x) != len(original_pid):
        raise ValueError("Prepared SleepNet epochs and tensors do not align.")
    epochs.loc[epochs.status.eq("ready"), "status"] = "outside_inference"
    epochs["sequence_id"] = pd.array([pd.NA] * len(epochs), dtype="Int32")
    epochs["inference_window_id"] = pd.array([pd.NA] * len(epochs), dtype="Int32")
    tensor_rows, ids, sequence_id = [], [], 0
    for window_id, window in enumerate(windows.itertuples(index=False), 1):
        inside = epochs.start.ge(window.spt_start) & epochs.end.le(window.spt_end)
        epochs.loc[inside, "inference_window_id"] = window_id
        selected = np.flatnonzero(inside.iloc[ready_positions].to_numpy())
        if not len(selected):
            continue
        breaks = ((np.diff(ready_positions[selected]) != 1)
                  | (np.diff(original_pid[selected]) != 0))
        edges = np.r_[0, np.flatnonzero(breaks) + 1, len(selected)]
        for a, b in zip(edges[:-1], edges[1:]):
            rows = selected[a:b]
            sequence_id += 1
            tensor_rows.extend(rows)
            ids.extend([sequence_id] * len(rows))
            epochs.loc[ready_positions[rows], "status"] = "ready"
            epochs.loc[ready_positions[rows], "sequence_id"] = sequence_id
    return epochs, x[np.asarray(tensor_rows, dtype=int)], np.asarray(ids, dtype=np.int32), windows


class SleepNetSession:
    """Load the model once in its own interpreter for an entire notebook run."""
    def __init__(self, options, log_path=None):
        self.options = SleepNetOptions.from_mapping(options)
        self.log_path = log_path

    def _command(self):
        self.options.require_runtime()
        return [str(self.options.inference_python), str(Path(__file__).with_name("sleepnet_worker.py")),
                "--source-repo", str(self.options.source_repo), "--weights-path", str(self.options.weights_path),
                "--device", self.options.device]

    def preflight(self):
        """Verify hashes/environment metadata without loading weights or data."""
        completed = subprocess.run(self._command() + ["--check-only"], capture_output=True, text=True, timeout=60)
        if completed.returncode:
            raise RuntimeError(completed.stderr or completed.stdout)
        return json.loads(completed.stdout)

    def __enter__(self):
        self.temporary = TemporaryDirectory(prefix="sleepnet-")
        self.log = open(self.log_path or Path(self.temporary.name) / "worker.log", "a")
        try:
            self.process = subprocess.Popen(self._command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True, bufsize=1)
            response = self._response()
            self.report = response["report"]
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def _response(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("SleepNet process stopped; inspect its worker log.")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "SleepNet inference failed."))
        return response

    def infer(self, x, pid):
        input_path = Path(self.temporary.name) / "input.npz"
        output_path = Path(self.temporary.name) / "output.npz"
        output_path.unlink(missing_ok=True)
        np.savez(input_path, x=x, pid=pid)
        self.process.stdin.write(json.dumps({"input_path": str(input_path), "output_path": str(output_path)}) + "\n")
        self.process.stdin.flush()
        self._response()
        with np.load(output_path, allow_pickle=False) as data:
            return data["labels"].copy(), data["probabilities"].copy()

    def __exit__(self, *exc):
        if hasattr(self, "process"):
            try:
                if self.process.poll() is None:
                    self.process.stdin.write('{"command":"close"}\n')
                    self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
        if hasattr(self, "log"):
            self.log.close()
        if hasattr(self, "temporary"):
            self.temporary.cleanup()


def run_sleepnet(calibrated_df, nonwear_df, *, inference_windows, options=None,
                 timezone="Europe/Rome", session=None, prepared_input=None):
    options = SleepNetOptions.from_mapping(options)
    if prepared_input is None:
        prepared_input = prepare_sleepnet_input(calibrated_df, nonwear_df, timezone=timezone)
    epochs, x, pid, windows = select_inference_windows(prepared_input, inference_windows, timezone=timezone)
    report = {"sequence_policy": SEQUENCE_POLICY, "inference_padding_minutes": 0}
    if len(x):
        with nullcontext(session) if session is not None else SleepNetSession(options) as runtime:
            labels, probabilities = runtime.infer(x, pid)
            if (np.shape(labels) != (len(x),) or np.shape(probabilities) != (len(x), 5)
                    or not np.isin(labels, range(5)).all() or not np.isfinite(probabilities).all()
                    or (probabilities < 0).any() or (probabilities > 1).any()
                    or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
                raise ValueError("SleepNet output does not match prepared epochs.")
            # Input tensors follow sequences in chronological order.
            ready = epochs.status.eq("ready")
            epochs.loc[ready, "raw_label"] = labels.astype(np.int16)
            epochs.loc[ready, ["p_wake", "p_n1", "p_n2", "p_n3", "p_rem"]] = probabilities
            epochs.loc[ready, "status"] = "scored"
            report = dict(runtime.report, sequence_policy=SEQUENCE_POLICY, inference_padding_minutes=0)
    # Keep the existing pipeline's timestamp representation for guider joins.
    reference = pd.DatetimeIndex(calibrated_df["time"].head(1).to_list())
    for column in ("start", "end"):
        epochs[column] = epochs[column].dt.tz_convert(reference.tz or timezone)
        if reference.tz is None:
            epochs[column] = epochs[column].dt.tz_localize(None)
    for column in windows:
        windows[column] = windows[column].dt.tz_convert(reference.tz or timezone)
        if reference.tz is None:
            windows[column] = windows[column].dt.tz_localize(None)
    windows.insert(0, "inference_window_id", np.arange(1, len(windows) + 1))
    bouts = sleep_bouts(epochs)
    boundary_bouts = bouts.loc[bouts.duration >= pd.Timedelta(minutes=options.boundary_min_minutes)].copy()
    return dict(epochs=epochs, raw_sleep_bouts=bouts, boundary_bouts=boundary_bouts,
                inference_windows=windows, runtime=report)


def compute_sleepnet_from_guider(guider_df, boundary_bouts, epochs, nonwear_df, **kwargs):
    """Use sustained bouts only for SPT edges; use ALL raw labels inside SPT."""
    out, assigned = compute_sleep_from_guider(guider_df, boundary_bouts, nonwear_df, **kwargs)
    out["sleep_metrics_complete"] = False
    out["sleep_metrics_available"] = False
    out["sleep_metrics_basis"] = "scored_epochs"
    out["sleep_metrics_status"] = "no_sustained_sleep_boundary"
    raw_bouts = sleep_bouts(epochs)
    metric_bouts = []
    for idx, row in out.iterrows():
        if not row.spt_found:
            out.loc[idx, "sleep_metrics_complete"] = False
            out.loc[idx, "sleep_metrics_status"] = "no_sustained_sleep_boundary"
            continue
        selected = epochs.loc[(epochs.start < row.spt_end) & (epochs.end > row.spt_start)].sort_values("start").copy()
        durations = (selected.end.clip(upper=row.spt_end) - selected.start.clip(lower=row.spt_start))
        scored = selected.raw_label.notna()
        known = durations[scored].sum()
        unknown = row.spt_dur - known
        out.loc[idx, "prediction_coverage_fraction"] = known / row.spt_dur
        out.loc[idx, "unscored_dur_in_spt"] = unknown
        out.loc[idx, "observed_tst"] = durations[scored & selected.raw_label.gt(0).fillna(False)].sum()
        out.loc[idx, "observed_wake"] = durations[scored & selected.raw_label.eq(0).fillna(False)].sum()
        bouts = raw_bouts.loc[(raw_bouts.start < row.spt_end) & (raw_bouts.end > row.spt_start)].copy()
        bouts["start"] = bouts.start.clip(lower=row.spt_start)
        bouts["end"] = bouts.end.clip(upper=row.spt_end)
        bouts["duration"] = bouts.end - bouts.start
        bouts["night_id"] = row.night_id
        metric_bouts.append(bouts)
        metrics = sleep_metrics(pd.DataFrame({"night_id": [row.night_id], "start": [row.spt_start], "end": [row.spt_end]}), bouts).iloc[0]
        for column, value in metrics.items():
            if column not in {"night_id", "spt_start", "spt_end", "spt_dur"}:
                out.loc[idx, column] = value
        complete = unknown <= pd.Timedelta(microseconds=1)
        out.loc[idx, "sleep_metrics_complete"] = complete
        out.loc[idx, "sleep_metrics_available"] = True
        out.loc[idx, "sleep_metrics_status"] = "complete" if complete else "computed_from_scored_epochs"
        # Gap-based metrics would treat unknown time between sleep bouts as
        # wake. Instead count only observed wake and confirmed sleep->wake
        # transitions, with continuity broken at unknown epochs/timestamp gaps.
        asleep = selected.raw_label.gt(0).fillna(False)
        awake = selected.raw_label.eq(0).fillna(False)
        continuous = selected.start.eq(selected.end.shift())
        awakenings = int((awake & continuous & asleep.shift(fill_value=False)).sum())
        wake_starts = awake & ~(continuous & awake.shift(fill_value=False))
        wake_runs = durations[awake].groupby(wake_starts.cumsum()[awake]).sum()
        tst = durations[asleep].sum()
        out.loc[idx, "TST"] = tst
        out.loc[idx, "WASO"] = durations[awake].sum()
        out.loc[idx, "max_wake_gap"] = wake_runs.max() if len(wake_runs) else pd.Timedelta(0)
        out.loc[idx, "n_awakenings"] = awakenings
        out.loc[idx, "sleep_efficiency"] = tst / row.spt_dur
        out.loc[idx, "sleep_efficiency_scored"] = tst / known if known > pd.Timedelta(0) else np.nan
        out.loc[idx, "awakenings_per_hour_spt"] = awakenings / (row.spt_dur.total_seconds() / 3600)
        out.loc[idx, "fragmentation_awakenings_per_hour_tst"] = awakenings / (tst.total_seconds() / 3600) if tst > pd.Timedelta(0) else np.nan
    raw_assigned = pd.concat(metric_bouts, ignore_index=True) if metric_bouts else pd.DataFrame(columns=["night_id", "start", "end", "duration"])
    return out, assigned, raw_assigned
