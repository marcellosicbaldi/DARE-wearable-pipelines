"""Coverage diagnostics shared by cardio aggregation and final-data masking."""

import numpy as np
import pandas as pd


HRV_SUPPORT_COLUMNS = (
    "hrv_retained_minutes_total",
    "hrv_retained_minutes_per_night_min",
    "hrv_retained_minutes_per_night_median",
    "hrv_coverage_fraction_per_night_min",
    "hrv_coverage_fraction_per_night_median",
    "hrv_n_windows_per_night_min",
    "hrv_n_windows_per_night_median",
    "hrv_interpolated_fraction_nightly_median",
    "hrv_interpolated_fraction_window_max",
)


def union_seconds(starts, ends):
    """Elapsed time in the union of half-open intervals; never fill gaps."""
    starts, ends = pd.DatetimeIndex(starts), pd.DatetimeIndex(ends)
    if len(starts) != len(ends) or starts.hasnans or ends.hasnans:
        raise ValueError("Coverage requires nonmissing, paired interval bounds.")
    starts, ends = starts.as_unit("ns").asi8, ends.as_unit("ns").asi8
    if not len(starts):
        return 0.0
    if (ends <= starts).any():
        raise ValueError("Coverage requires positive, paired interval bounds.")
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    previous_end = np.maximum.accumulate(ends)
    lengths = np.maximum(0, ends[1:] - np.maximum(starts[1:], previous_end[:-1]))
    return float((ends[0] - starts[0] + lengths.sum()) / 1e9)
