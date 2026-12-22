"""Preserve nightly sleep selection and enforce metric-specific support."""
from __future__ import annotations

import numpy as np
import pandas as pd


SLEEP_SELECTION_FIELDS = {
    "tst_min": "sleep_tst_min",
    "waso_min": "sleep_waso_min",
    "spt_duration_min": "sleep_spt_duration_min",
    "sleep_efficiency": "sleep_efficiency",
    "n_awakenings": "sleep_n_awakenings",
    "longest_sleep_bout_min": "sleep_longest_sleep_bout_min",
    "longest_wake_bout_min": "sleep_longest_wake_bout_min",
    "sleep_fragmentation_awakenings_per_hour_tst": "sleep_fragmentation_awakenings_per_hour_tst",
    "spt_start_clock_h": "sleep_spt_start_clock_h",
    "spt_end_clock_h": "sleep_spt_end_clock_h",
    "guider_start_clock_h": "sleep_guider_start_clock_h",
    "guider_end_clock_h": "sleep_guider_end_clock_h",
}
SELECTED_SLEEP_COLUMNS = ("sleep_source", "sleep_n_valid_nights", *SLEEP_SELECTION_FIELDS.values())
PRIMARY_SLEEP_METADATA_COLUMNS = (
    "sleep_time_support_policy", "sleep_missing_max_seconds", "sleep_missing_assume_sleep",
    "sleep_n_assumed_sleep_nights", "sleep_assumed_sleep_minutes_total",
)


def order_primary_sleep_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Place selected sleep and its metadata before the source-specific block.

    Preserve the relative order and values of both the moved and other columns.
    Exclusion flags and clinical sleep fields are not selected measurements.
    """
    from .nightly_sleep import NIGHTLY_METADATA
    primary = set(SELECTED_SLEEP_COLUMNS + PRIMARY_SLEEP_METADATA_COLUMNS + NIGHTLY_METADATA)
    moved = [column for column in frame if column in primary]
    remaining = [column for column in frame if column not in primary]
    if not moved:
        return frame
    if "has_redcap" in remaining:
        position = remaining.index("has_redcap") + 1
    elif "sleep_diary_n_valid_nights" in remaining:
        position = remaining.index("sleep_diary_n_valid_nights")
    else:
        return frame
    return frame.loc[:, remaining[:position] + moved + remaining[position:]]


def add_prioritized_sleep(frame: pd.DataFrame, *, min_valid_nights: int = 3) -> pd.DataFrame:
    """Enforce support on precomputed nightly selection without reselecting it.

    Source-only historical tables retain the legacy subject-level selector.
    Production sleep aggregation/GP assembly provide the nightly policy marker
    and metric-specific counts; pooled values are never reconstructed from
    source-level means or medians. Legacy eligibility requires a usable TST
    and enough nights after all exclusions.
    Missing individual fields within the chosen source remain missing.  When
    final column selection has removed a source's clocks, an existing selected
    value is retained only if the selected source remains the same.
    """
    out = frame.copy()
    if 'sleep_selection_policy' in out:
        from .nightly_sleep import NIGHTLY_SLEEP_POLICY
        policies = set(out.sleep_selection_policy.dropna())
        if policies.difference({NIGHTLY_SLEEP_POLICY}):
            raise ValueError('Unsupported sleep selection policy; refresh nightly aggregation.')
        for target in SLEEP_SELECTION_FIELDS.values():
            if target not in out:
                continue
            count = target + '_n_valid_nights'
            counts = pd.to_numeric(out[count], errors='coerce') if count in out else pd.Series(np.nan, index=out.index)
            if (out[target].notna() & (counts.isna() | out.sleep_selection_policy.isna())).any():
                raise ValueError(f'Populated {target} requires nightly selection policy and {count}.')
            out[target] = out[target].mask(counts.lt(min_valid_nights) | ~np.isfinite(counts))
        return order_primary_sleep_columns(out)
    if not {"sleep_diary_tst_min", "hdcza_tst_min"}.intersection(out):
        return out

    def numeric(column):
        values = out[column] if column in out else pd.Series(np.nan, index=out.index)
        return pd.to_numeric(values, errors="coerce")

    source = pd.Series(pd.NA, index=out.index, dtype="string")
    nights = pd.Series(np.nan, index=out.index)
    masks = {}
    for prefix, label in (("sleep_diary", "sleep_diary"), ("hdcza", "HDCZA")):
        count = numeric(f"{prefix}_n_valid_nights")
        tst = numeric(f"{prefix}_tst_min")
        eligible = source.isna() & np.isfinite(tst) & tst.ge(0) & count.ge(min_valid_nights)
        source.loc[eligible] = label
        nights.loc[eligible] = count.loc[eligible]
        masks[prefix] = eligible

    previous_source = out.get("sleep_source", pd.Series(pd.NA, index=out.index, dtype="string"))
    for suffix, target in SLEEP_SELECTION_FIELDS.items():
        selected = pd.Series(np.nan, index=out.index)
        for prefix, eligible in masks.items():
            column = f"{prefix}_{suffix}"
            if column in out:
                values = numeric(column)
            elif target in out:
                # Some source clocks are intentionally omitted from final files.
                values = numeric(target).where(previous_source.eq(source).fillna(False))
            else:
                values = pd.Series(np.nan, index=out.index)
            selected.loc[eligible] = values.loc[eligible]
        out[target] = selected
    out["sleep_source"] = source
    out["sleep_n_valid_nights"] = nights
    return order_primary_sleep_columns(out)
