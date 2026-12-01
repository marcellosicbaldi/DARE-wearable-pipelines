"""Explore saved HRV pipelines without rerunning extraction or SQA inference."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from dare_wearables.visualization.hrv_legacy import filter_participant_hrv


def _local_times(values, zone):
    result = []
    for value in values:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            result.append(pd.NaT)
        else:
            result.append(stamp.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
                          if stamp.tz is None else stamp.tz_convert(zone))
    index = pd.DatetimeIndex(result)
    return index.tz_localize(zone) if index.tz is None else index


def _parse_windows(frame, zone):
    frame = frame.copy()
    for name in ("window_start", "window_end", "time", "start", "end", "start_time", "end_time"):
        if name in frame:
            frame[name] = _local_times(frame[name], zone)
    return frame


def _read_range(path, start, end, zone, *, columns=None):
    """Predicate-read one night; never guess ambiguous naive source times."""
    path = Path(path)
    parquet = pq.ParquetFile(path)
    metadata = json.loads(parquet.schema_arrow.metadata[b"pandas"])
    indices = [name for name in metadata["index_columns"] if isinstance(name, str)]
    if not indices:
        if parquet.metadata.num_rows:
            raise ValueError(f"Expected a saved datetime index: {path}")
        return pd.DataFrame(columns=columns or parquet.schema_arrow.names,
                            index=pd.DatetimeIndex([], tz=zone))
    column = indices[0]
    index_type = parquet.schema_arrow.field(column).type
    left = start.tz_convert(index_type.tz) if index_type.tz else start.tz_convert(zone).tz_localize(None)
    right = end.tz_convert(index_type.tz) if index_type.tz else end.tz_convert(zone).tz_localize(None)
    fields = None if columns is None else list(dict.fromkeys([column, *columns]))
    frame = pq.read_table(path, columns=fields,
                          filters=[(column, ">=", left), (column, "<=", right)]).to_pandas()
    if frame.index.tz is None:
        localized = frame.index.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        frame = frame.loc[~localized.isna()].copy()
        frame.index = localized[~localized.isna()]
    else:
        frame.index = frame.index.tz_convert(zone)
    return frame.loc[(frame.index >= start) & (frame.index <= end)].sort_index(kind="stable")


def union_spans(spans):
    result = []
    for start, end in sorted((a, b) for a, b in spans if pd.notna(a) and pd.notna(b) and b > a):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def mask_spans(index, mask, *, frequency=64):
    """Exact threshold runs; retain short episodes and split physical gaps."""
    if not len(index):
        return []
    mask = np.asarray(mask, dtype=bool)
    cadence = np.isclose(np.diff(index.asi8)/1e9, 1/frequency, rtol=1e-5, atol=2e-8)
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1] | ~cadence])
    stops = np.flatnonzero(mask & np.r_[~mask[1:] | ~cadence, True])
    dt = pd.Timedelta(seconds=1/frequency)
    return [(index[a], index[b]+dt) for a, b in zip(starts, stops)]


def covered(index, spans):
    result = np.zeros(len(index), dtype=bool)
    for start, end in union_spans(spans):
        result |= (index >= start) & (index <= end)
    return result


def _unknown_spans(start, end, known):
    result, left = [], start
    for a, b in union_spans(known):
        a, b = max(a, start), min(b, end)
        if a > left:
            result.append((left, a))
        left = max(left, b)
    if left < end:
        result.append((left, end))
    return result


def _ibi_frame(frame, spans=None):
    frame = frame.copy()
    column = next((name for name in ("ibi", "0", 0) if name in frame), None)
    frame["ibi_ms"] = pd.to_numeric(frame[column], errors="coerce")*1000 if column is not None else np.nan
    if "quiet_segment_id" in frame:
        frame["segment"] = frame.quiet_segment_id
    else:
        frame["segment"] = -1
        for segment, (start, end) in enumerate(spans or []):
            frame.loc[(frame.index >= start) & (frame.index <= end), "segment"] = segment
    return frame


@dataclass
class HRVNight:
    participant: str
    day: int
    start: pd.Timestamp
    end: pd.Timestamp
    timezone: str
    raw: pd.DataFrame
    old_ibi: pd.DataFrame
    new_ibi: pd.DataFrame
    old_windows: pd.DataFrame
    new_windows: pd.DataFrame
    bursts: list
    artifacts: list
    unscored: list
    corrections: list
    old_supports: list
    new_supports: list
    accepted_supports: list
    notes: list[str] = field(default_factory=list)

    def summary(self):
        return pd.Series({"participant": self.participant, "night": self.day,
                          "start": self.start, "end": self.end, "raw_samples": len(self.raw),
                          "old_ibi_samples": len(self.old_ibi), "new_ibi_samples": len(self.new_ibi),
                          "old_saved_windows": len(self.old_windows), "new_candidates": len(self.new_windows),
                          "new_retained_windows": int(self.new_windows.get("retained", pd.Series(dtype=bool)).sum()),
                          "notes": "; ".join(self.notes)})


class HRVExplorer:
    """Locate original and recovered nights from the frozen cohort manifest."""

    def __init__(self, run_root, *, timezone="Europe/Rome"):
        root = Path(run_root).expanduser().resolve()
        if (root/"final/run_manifest.json").exists():
            root = root/"final"
        self.root, self.timezone = root, timezone
        manifest = json.loads((root/"run_manifest.json").read_text())
        if not manifest.get("complete"):
            raise ValueError("Select a completed cohort run")
        self.inventory = manifest["inventory"]
        self.subjects = {s["participant"]: s for s in self.inventory["subjects"]}
        self.sources = json.loads((root/"night_sources.json").read_text()) if (root/"night_sources.json").exists() else {}

    def _subject(self, participant):
        key = str(participant).strip().lstrip("0") or "0"
        matches = [s for name, s in self.subjects.items() if (name.lstrip("0") or "0") == key]
        if len(matches) != 1:
            raise KeyError(f"Participant {participant!r} is not in this run")
        return matches[0]

    def nights(self, participant):
        subject = self._subject(participant)
        states = {s["day"]: s for s in self.sources.get(subject["participant"], [])}
        rows = []
        for spec in subject["nights"]:
            status = states.get(spec["day"], {})
            rows.append({"night": spec["day"], "legacy_day": spec.get("legacy_day"),
                         "start": spec["night"]["spt_start"], "end": spec["night"]["spt_end"],
                         "new_candidates": status.get("n_candidates"),
                         "new_retained": status.get("n_retained_windows"),
                         "status": status.get("status", "unknown"), "recovered": status.get("recovered", False)})
        return pd.DataFrame(rows, columns=["night", "legacy_day", "start", "end", "new_candidates", "new_retained", "status", "recovered"])

    def load(self, participant, day):
        subject = self._subject(participant)
        matches = [s for s in subject["nights"] if s["day"] == day]
        if not matches:
            raise ValueError(f"Night {day} is not selected for {subject['participant']}")
        spec = matches[0]
        start, end = _local_times([spec["night"]["spt_start"], spec["night"]["spt_end"]], self.timezone)
        if pd.isna(start) or pd.isna(end):
            raise ValueError("This night has an unresolved DST boundary. Its physical start/end cannot be guessed.")
        states = {s["day"]: s for s in self.sources.get(subject["participant"], [])}
        state = states.get(day, {})
        new_dir = Path(state["output_dir"]) if state.get("output_dir") else (
            self.root/"night_runs"/subject["participant"]/f"night_{day:03d}"/"silver"/
            subject["participant"]/self.inventory["visit"]/"Empatica/hrv")
        sensor = Path(subject["sources"]["ppg"]["path"]).parent
        raw = _read_range(subject["sources"]["ppg"]["path"], start, end, self.timezone, columns=["ppg"])
        old_all = pd.read_csv(subject["sources"]["legacy_windows"]["path"]) if "legacy_windows" in subject["sources"] else pd.DataFrame()
        if len(old_all):
            filtered, _, _ = filter_participant_hrv(old_all, subject=subject["participant"])
            old_all["rmssd_legacy_filtered"] = filtered.rmssd
        old = old_all.loc[old_all.day.eq(spec.get("legacy_day"))].copy() if len(old_all) else old_all
        old = _parse_windows(old, self.timezone)
        old_supports = union_spans(zip(old.window_start, old.window_end)) if len(old) else []
        old_ibi_path = sensor/"hrv/ibi_quiet.parquet"
        old_ibi = _ibi_frame(_read_range(old_ibi_path, start, end, self.timezone), old_supports) if old_ibi_path.exists() else _ibi_frame(pd.DataFrame(index=pd.DatetimeIndex([], tz=self.timezone)))
        notes = []
        if (new_dir/"hrv_windows_all.csv").exists():
            new = _parse_windows(pd.read_csv(new_dir/"hrv_windows_all.csv"), self.timezone)
            for name in ("retained", "quality_pass", "metrics_valid"):
                new[name] = new[name].astype(str).str.lower().eq("true")
            new_ibi = _ibi_frame(_read_range(new_dir/"ibi_quiet.parquet", start, end, self.timezone))
            quality = _read_range(new_dir/"sqa_samples.parquet", start, end, self.timezone)
            bursts = _parse_windows(pd.read_csv(new_dir.parent/"nocturnal_bursts/bursts_used.csv"), self.timezone)
            quiet = _parse_windows(pd.read_csv(new_dir/"quiet_periods.csv"), self.timezone)
        else:
            notes.append("New output unavailable: "+state.get("error", state.get("status", "no checkpoint")))
            new = pd.DataFrame(columns=["window_start", "window_end", "time", "rmssd", "retained"])
            new_ibi = _ibi_frame(pd.DataFrame(index=pd.DatetimeIndex([], tz=self.timezone)))
            quality = pd.DataFrame(columns=["artifact_score"], index=pd.DatetimeIndex([], tz=self.timezone))
            bursts = quiet = pd.DataFrame(columns=["start", "end"])
        accepted = new.loc[new.retained]
        accepted_supports = union_spans(zip(accepted.window_start, accepted.window_end))
        new_ibi["accepted_support"] = covered(new_ibi.index, accepted_supports)
        artifact_scores = pd.to_numeric(quality.artifact_score, errors="coerce").to_numpy()
        artifacts = mask_spans(quality.index, np.isfinite(artifact_scores) & (artifact_scores >= .5))
        known = mask_spans(quality.index, np.isfinite(artifact_scores))
        corrections = []
        if "interpolated" in new_ibi and "start_time" in new_ibi:
            corrected = _parse_windows(new_ibi.loc[new_ibi.interpolated.fillna(False)], self.timezone)
            corrections = union_spans(zip(corrected.start_time, corrected.end_time))
        if state.get("recovered"):
            notes.append("Recovered source timing: diagnostics use the recovery checkpoint; raw PPG remains original")
        if raw.index.has_duplicates:
            notes.append("Raw PPG contains duplicate timestamps; all source samples are retained for inspection")
        if not len(accepted):
            notes.append("No new windows passed; pre-SQA IBIs and rejected RMSSD remain visible")
        return HRVNight(subject["participant"], day, start, end, self.timezone, raw, old_ibi, new_ibi,
                        old, new, union_spans(zip(bursts.start, bursts.end)), artifacts,
                        _unknown_spans(start, end, known), corrections, old_supports,
                        list(zip(quiet.start, quiet.end)), accepted_supports, notes)


def minute_rmssd(ibi, start, end, supports, *, accepted_supports=None):
    """Optional diagnostic: 60-s windows / 60-s step, never joining supports."""
    rows = []
    left = start
    while left+pd.Timedelta(minutes=1) <= end:
        right = left+pd.Timedelta(minutes=1)
        local = ibi.loc[(ibi.index >= left) & (ibi.index <= right)]
        supported = any(a <= left and b >= right for a, b in supports)
        values = local.ibi_ms.to_numpy(float)
        valid = (supported and len(local) >= 30 and local.index.is_unique and local.segment.nunique() == 1
                 and np.isfinite(values).all() and (values > 0).all())
        value = float(np.sqrt(np.mean(np.diff(values)**2))) if valid else np.nan
        retained = valid and (accepted_supports is None or any(a <= left and b >= right for a, b in accepted_supports))
        rows.append({"time": left+pd.Timedelta(seconds=30), "rmssd": value, "retained": retained})
        left = right
    return pd.DataFrame(rows, columns=["time", "rmssd", "retained"])


def display_samples(x, y, left, right, *, max_points=40000):
    """Overview extrema only; zoom restores every native sample. Keep gaps."""
    a = np.searchsorted(x, left, side="left")
    b = np.searchsorted(x, right, side="right")
    x, y = x[a:b], y[a:b]
    if not len(x):
        return x, y, False
    points = np.arange(len(x))
    thinned = len(x) > max_points
    if thinned:
        edges = np.linspace(0, len(x), max_points//2+1, dtype=int)
        selected = [0, len(x)-1]
        for a, b in zip(edges[:-1], edges[1:]):
            local = np.where(np.isfinite(y[a:b]), y[a:b], np.nan)
            if np.isfinite(local).any():
                selected.extend((a+int(np.nanargmin(local)), a+int(np.nanargmax(local))))
        points = np.unique(selected)
    gaps = ((np.diff(x)*86400 > 1.5/64) | (np.diff(x) <= 0)
            | ~np.isfinite(y[:-1]) | ~np.isfinite(y[1:]))
    prefix = np.r_[0, np.cumsum(gaps)]
    break_before = np.r_[False, np.diff(prefix[points]) > 0]
    xp, yp = x[points], y[points]
    positions = np.flatnonzero(break_before)
    return np.insert(xp, positions, np.nan), np.insert(yp, positions, np.nan), thinned


def _line_data(times, values, *, groups=None, max_gap=None):
    import matplotlib.dates as mdates
    x = mdates.date2num(pd.DatetimeIndex(times).to_numpy(dtype="datetime64[ns]"))
    y = np.asarray(values, float)
    if not len(x):
        return x, y
    split = np.zeros(max(0, len(x)-1), dtype=bool)
    if groups is not None:
        g = np.asarray(groups)
        split |= g[1:] != g[:-1]
    if max_gap is not None:
        split |= np.diff(x)*86400 > max_gap
    split |= np.diff(x) <= 0
    positions = np.flatnonzero(split)+1
    return np.insert(x, positions, np.nan), np.insert(y, positions, np.nan)


class HRVNightPlot:
    """Linked Qt-friendly axes, native-sample zoom and a night-range slider."""

    def __init__(self, data, *, start_minute=0, view_minutes=10, rmssd_mode="saved", legacy_iqr=False,
                 include_legacy_short=False, show_rejected=True, shade_ibi_corrections=False):
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        from matplotlib.widgets import RangeSlider

        if rmssd_mode not in ("saved", "1min"):
            raise ValueError("rmssd_mode must be 'saved' or '1min'")
        self.data, self._busy, self._spans = data, False, []
        self.fig, self.axes = plt.subplots(3, 1, sharex=True, figsize=(16, 9),
                                           gridspec_kw={"height_ratios": [2, 1, 1]})
        self.fig.subplots_adjust(left=.075, right=.985, bottom=.15, top=.88, hspace=.12)
        self.fig.suptitle(f"Participant {data.participant} · night {data.day} · {data.start:%Y-%m-%d}\n"
                          "Orange: padded movement bursts · red: SQA artifact samples · gray: unscored PPG", y=.98)
        self.axes[0].set_ylabel("Raw PPG\n(native units)")
        self.axes[1].set_ylabel("Cleaned IBI (ms)")
        self.axes[2].set_ylabel("RMSSD (ms)")
        self.axes[2].set_xlabel(f"Local time ({data.timezone})")
        self.raw_line, = self.axes[0].plot([], [], color="#344054", lw=.65, label="Raw PPG")
        self._raw_x = mdates.date2num(data.raw.index.to_numpy(dtype="datetime64[ns]"))
        self._raw_y = data.raw.ppg.to_numpy(float)
        old_color, new_color, rejected_color = "#53657b", "#008a83", "#bd7064"
        self.axes[1].plot(*_line_data(data.old_ibi.index, data.old_ibi.ibi_ms, groups=data.old_ibi.segment, max_gap=5),
                          color=old_color, lw=.9, alpha=.8, label="Old cleaned IBI")
        if show_rejected:
            self.axes[1].plot(*_line_data(data.new_ibi.index, data.new_ibi.ibi_ms, groups=data.new_ibi.segment, max_gap=5),
                              color=new_color, lw=.8, alpha=.35, ls="--", label="New IBI before SQA selection")
        kept_ibi = data.new_ibi.ibi_ms.where(data.new_ibi.accepted_support)
        self.axes[1].plot(*_line_data(data.new_ibi.index, kept_ibi, groups=data.new_ibi.segment, max_gap=5),
                          color=new_color, lw=1.1, label="New IBI within retained windows")
        if rmssd_mode == "saved":
            old = data.old_windows.copy()
            if len(old) and not include_legacy_short:
                old = old.loc[np.isclose(old.window_length_s, 300)]
            old_values = old.get("rmssd_legacy_filtered" if legacy_iqr else "rmssd", pd.Series(dtype=float))
            new = data.new_windows
            old_label = "Old saved RMSSD"+(" (legacy IQR)" if legacy_iqr else " (untrimmed)")
            subtitle = "Saved window estimates · five-minute windows / one-minute step; native centers retained"
            if include_legacy_short:
                subtitle += " · includes legacy short windows"
        else:
            old = minute_rmssd(data.old_ibi, data.start, data.end, data.old_supports)
            new = minute_rmssd(data.new_ibi, data.start, data.end, data.new_supports, accepted_supports=data.accepted_supports)
            old_values = old.rmssd
            old_label = "Old IBI: diagnostic 60-s RMSSD"
            subtitle = "Diagnostic one-minute windows / one-minute step · recomputed from saved IBIs, without IQR"
        self.axes[2].plot(*_line_data(old.get("time", []), old_values, max_gap=60.01),
                          color=old_color, marker=".", ms=5, lw=.9, label=old_label)
        if show_rejected and len(new):
            rejected = new.loc[~new.retained]
            self.axes[2].plot(*_line_data(rejected.time, rejected.rmssd, max_gap=60.01), color=rejected_color,
                              marker="x", ms=4, lw=.6, alpha=.6, label="New rejected / outside retained support")
        accepted = new.loc[new.retained] if len(new) else new
        self.axes[2].plot(*_line_data(accepted.get("time", []), accepted.get("rmssd", []), max_gap=60.01),
                          color=new_color, marker="o", ms=4, lw=1, label="New retained RMSSD")
        self.axes[2].set_title(subtitle, fontsize=9, loc="left")
        self._span_layers = [(data.unscored, "#98a2b3", .13), (data.bursts, "#f6a23b", .28),
                             (data.artifacts, "#dd5361", .22)]
        patches = [Patch(color=color, alpha=alpha, label=label) for color, alpha, label in
                   [("#f6a23b", .28, "Movement bursts (new padded exclusions)"), ("#dd5361", .22, "SQA artifact score ≥0.5"),
                    ("#98a2b3", .13, "Unscored PPG")]]
        if shade_ibi_corrections:
            self._span_layers.append((data.corrections, "#9467bd", .25))
            patches.append(Patch(color="#9467bd", alpha=.25, label="New corrected IBI spans"))
        self.axes[0].legend(handles=patches, loc="upper right", fontsize=8, ncol=2)
        for ax in self.axes:
            ax.grid(alpha=.15)
        for ax in self.axes[1:]:
            ax.legend(loc="upper right", fontsize=8)
        locator = mdates.AutoDateLocator(minticks=4, maxticks=12)
        self.axes[2].xaxis.set_major_locator(locator)
        self.axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=ZoneInfo(data.timezone)))
        self._origin = mdates.date2num(data.start.to_datetime64())
        self._duration = (data.end-data.start).total_seconds()/60
        self._note = self.fig.text(.075, .035, "; ".join(data.notes), fontsize=8, color="#667085")
        slider_ax = self.fig.add_axes([.16, .075, .73, .025])
        stop = min(self._duration, start_minute+view_minutes)
        self.slider = RangeSlider(slider_ax, "Minutes from SPT start", 0, self._duration,
                                  valinit=(start_minute, stop), valstep=None, valfmt="%.1f")
        self.slider.on_changed(lambda values: self.set_view(values[0], max(values[1]-values[0], .01)))
        self.set_view(start_minute, view_minutes)
        for ax in self.axes:
            ax.callbacks.connect("xlim_changed", self._refresh)
        self.fig.canvas.mpl_connect("key_press_event", self._key)
        self._refresh(self.axes[0])

    def set_view(self, start_minute=0, view_minutes=10):
        width = min(max(float(view_minutes), .01), self._duration)
        left = min(max(float(start_minute), 0), max(0, self._duration-width))
        self.axes[0].set_xlim(self._origin+left/1440, self._origin+(left+width)/1440)
        return self

    def _key(self, event):
        if event.key in ("shift+left", "shift+right", "shift+home"):
            left, right = self.axes[0].get_xlim()
            width = (right-left)*1440
            offset = 0 if event.key == "shift+home" else (left-self._origin)*1440+(-1 if event.key == "shift+left" else 1)*width
            self.set_view(offset, width)

    def _refresh(self, axis):
        if self._busy:
            return
        self._busy = True
        try:
            import matplotlib.dates as mdates
            left, right = axis.get_xlim()
            x, y, thinned = display_samples(self._raw_x, self._raw_y, left, right)
            self.raw_line.set_data(x, y)
            for artist in self._spans:
                artist.remove()
            self._spans = []
            for intervals, color, alpha in self._span_layers:
                for a, b in intervals:
                    a, b = mdates.date2num(a.to_datetime64()), mdates.date2num(b.to_datetime64())
                    if b > left and a < right:
                        self._spans.append(self.axes[0].axvspan(max(a, left), min(b, right), color=color, alpha=alpha, lw=0))
            for ax in self.axes:
                local = []
                for line in ax.lines:
                    xx, yy = line.get_data()
                    xx, yy = np.asarray(xx, float), np.asarray(yy, float)
                    local.extend(yy[(xx >= left) & (xx <= right) & np.isfinite(yy)])
                if len(local):
                    low, high = min(local), max(local)
                    padding = max((high-low)*.08, .01)
                    ax.set_ylim(low-padding, high+padding)
            self.axes[0].set_title("Native PPG samples"+(" · overview extrema; zoom in for every sample" if thinned else ""), fontsize=9, loc="left")
            self.slider.eventson = False
            self.slider.set_val((max(0, (left-self._origin)*1440), min(self._duration, (right-self._origin)*1440)))
            self.slider.eventson = True
            self.fig.canvas.draw_idle()
        finally:
            self._busy = False


def plot_hrv_night(data, **kwargs):
    """Return a retained plot object; use its .fig, .axes, .slider and .set_view()."""
    return HRVNightPlot(data, **kwargs)
