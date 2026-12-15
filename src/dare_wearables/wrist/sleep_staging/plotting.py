"""Wall-clock hypnodensities with unavailable epochs left gray."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ppg import PROBABILITY_COLUMNS, STAGES


def plot_hypnodensity(predictions: pd.DataFrame, *, timezone="Europe/Rome", title=None):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from zoneinfo import ZoneInfo

    if predictions.empty:
        raise ValueError("No diary epochs to plot.")
    nights = list(predictions.groupby("night_id", sort=False))
    fig, axes = plt.subplots(len(nights), 1, figsize=(14, max(3.0, 2.1*len(nights))), squeeze=False, layout="constrained")
    colors = ["#e5a04b", "#76bbc6", "#315c8b", "#b16aa2"]
    tz = ZoneInfo(timezone)
    for ax, (night_id, night) in zip(axes.flat, nights):
        night = night.sort_values("epoch_start")
        starts = pd.to_datetime(night.epoch_start, utc=True).dt.tz_convert(tz)
        ends = pd.to_datetime(night.epoch_end, utc=True).dt.tz_convert(tz)
        ax.set_facecolor("#dedede")
        x = mdates.date2num(starts)
        widths = (ends - starts).dt.total_seconds().to_numpy()/86400
        probabilities = night[PROBABILITY_COLUMNS].to_numpy(dtype=float)
        valid = night.status.eq("predicted").to_numpy()
        baseline = np.zeros(len(night))
        for k, color in enumerate(colors):
            ax.bar(x[valid], probabilities[valid, k], width=widths[valid], bottom=baseline[valid],
                   align="edge", color=color, linewidth=0, rasterized=True)
            baseline += np.nan_to_num(probabilities[:, k])
        ax.set(xlim=(starts.iloc[0], ends.iloc[-1]), ylim=(0, 1), ylabel="Probability")
        ax.set_title(f"{night_id} · {starts.iloc[0]:%Y-%m-%d %H:%M} – {ends.iloc[-1]:%Y-%m-%d %H:%M}", loc="left", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=tz))
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel(f"Diary wall-clock time ({timezone})")
    handles = [Patch(color=c, label=s) for c, s in zip(colors, STAGES)]
    handles.append(Patch(color="#dedede", label="Unavailable / incomplete epoch"))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    if title:
        fig.suptitle(title)
    return fig
