"""Metric-specific support for summaries of walking-bout DMOs.

These are study support criteria, not validated Mobilise-D thresholds.  The
physiological exclusions are delegated to the pinned mobgap implementation,
including its dependent exclusions for walking speed.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import re

import numpy as np
import pandas as pd


SUPPORT_SUFFIXES = ("__n_valid_days", "__n_bouts", "__n_strides")
SUPPORT_RULE_COLUMN = "gait_quality_support_rule"
SUPPORT_RULE_VERSION = "bout_support_v1"


@dataclass(frozen=True)
class GaitQualityRule:
    min_bouts_mean: int = 10
    min_bouts_p90: int = 20
    min_bouts_cv: int = 20
    min_days: int = 3

    def __post_init__(self):
        for name, minimum in (("min_bouts_mean", 1), ("min_bouts_p90", 2),
                              ("min_bouts_cv", 2), ("min_days", 3)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")

    def minimum_bouts(self, statistic: str) -> int:
        return {"avg": self.min_bouts_mean, "p90": self.min_bouts_p90,
                "var": self.min_bouts_cv}[statistic]


def feature_spec(feature: str) -> tuple[str, str, str]:
    match = re.fullmatch(r"wb_(all|10_30|10|30|60)__(\w+)__(avg|p90|var)", feature)
    if match is None:
        raise ValueError(f"No gait quality support definition for {feature!r}.")
    return match.groups()


def duration_mask(duration: pd.Series, category: str) -> pd.Series:
    return {
        "all": duration.notna(),
        "10_30": duration.gt(10) & duration.le(30),
        "10": duration.gt(10), "30": duration.gt(30), "60": duration.gt(60),
    }[category]


def filtered_bouts(bouts: pd.DataFrame, *, cohort: str, height_m: float) -> pd.DataFrame:
    """Return exactly the metric masks used by MobilisedAggregator 1.0."""
    from mobgap.aggregation import MobilisedAggregator, apply_thresholds, get_mobilised_dmo_thresholds

    bouts = bouts.copy().reset_index(drop=True)
    bouts.index.name = "wb_id"
    mask = apply_thresholds(bouts, get_mobilised_dmo_thresholds(), cohort=cohort,
                            height_m=height_m, measurement_condition="free_living")
    return MobilisedAggregator(groupby=None).aggregate(bouts, wb_dmos_mask=mask).filtered_wb_dmos_


def assess_daily_support(
    bouts: pd.DataFrame, days: pd.DataFrame, features: list[str], *,
    cohort: str, height_m: float, rule: GaitQualityRule,
) -> pd.DataFrame:
    """Audit counts and eligibility without changing saved daily estimates.

    Reconstruct each daily DMO to detect stale or incompatible inputs.  Strides
    count the assembled strides in contributing bouts, not the number of
    individual strides with a valid estimate of a particular DMO.
    """
    from mobgap.aggregation import MobilisedAggregator

    specs = {feature: feature_spec(feature) for feature in features}
    required = {"day", "start", "end", "duration_s", "n_strides", *[s[1] for s in specs.values()]}
    missing = required.difference(bouts)
    if missing:
        raise ValueError(f"Missing per-bout support columns: {sorted(missing)}.")
    if days.day.isna().any() or days.day.duplicated().any():
        raise ValueError("Daily gait data require unique, nonmissing day keys.")
    if bouts.day.isna().any() or not bouts.day.isin(days.day).all():
        raise ValueError("Per-bout gait data contain missing or unknown day keys.")
    if bouts[["start", "end"]].isna().any().any() or bouts.duplicated(["day", "start", "end"]).any():
        raise ValueError("Per-bout gait data require unique, nonmissing day/start/end keys.")
    strides = pd.to_numeric(bouts.n_strides, errors="coerce")
    if not (np.isfinite(strides) & strides.ge(0) & strides.eq(np.floor(strides))).all():
        raise ValueError("Per-bout n_strides must be nonnegative integers.")
    for column in required.difference({"day"}):
        bouts = bouts.assign(**{column: pd.to_numeric(bouts[column], errors="raise")})
    filtered = filtered_bouts(bouts, cohort=cohort, height_m=height_m)
    rows = []
    for day in days.itertuples(index=False):
        original = bouts.loc[bouts.day.eq(day.day)]
        selected = filtered.loc[bouts.day.eq(day.day).to_numpy()]
        # Count fields may differ in dtype; the daily estimates themselves must
        # agree before their support can be asserted.
        rebuilt = (pd.Series(np.nan, index=features) if selected.empty else
                   MobilisedAggregator(groupby=None).aggregate(selected).aggregated_data_.iloc[0])
        for feature, (category, metric, statistic) in specs.items():
            value = getattr(day, feature)
            value = np.nan if pd.isna(value) else float(value)
            expected = rebuilt[feature]
            expected = np.nan if pd.isna(expected) else float(expected)
            if not np.isclose(value, expected, rtol=1e-7, atol=1e-9, equal_nan=True):
                raise ValueError(f"Day {day.day}, {feature}: saved daily value does not match "
                                 "per-bout data and metadata; refresh daily gait processing.")
            usable = duration_mask(selected.duration_s, category) & np.isfinite(selected[metric])
            n_bouts = int(usable.sum())
            n_strides = int(selected.loc[usable, "n_strides"].sum())
            minimum = rule.minimum_bouts(statistic)
            reason = ("invalid_wear_day" if not day.valid_day else
                      "missing_daily_estimate" if not np.isfinite(value) else
                      "insufficient_bouts" if n_bouts < minimum else "eligible")
            rows.append({"day": day.day, "date": getattr(day, "date", None), "metric": feature,
                         "duration_category": category, "statistic": statistic,
                         "daily_value": value, "n_candidate_bouts": len(original.loc[
                             duration_mask(original.duration_s, category)]),
                         "n_usable_bouts": n_bouts, "n_strides_in_usable_bouts": n_strides,
                         "valid_hours": day.valid_hours, "wear_valid_day": bool(day.valid_day),
                         "min_bouts": minimum, "min_days": rule.min_days,
                         "quality_valid_day": reason == "eligible", "reason": reason})
    return pd.DataFrame(rows)


def summarize_quality_support(audit: pd.DataFrame, rule: GaitQualityRule) -> pd.DataFrame:
    """Average supported daily summaries, giving each contributing day equal weight."""
    rows = []
    for (subject, visit), group in audit.groupby(["subject", "visit"], sort=True):
        row = {"subject": subject, "visit": visit, SUPPORT_RULE_COLUMN: SUPPORT_RULE_VERSION}
        for metric, part in group.groupby("metric", sort=False):
            eligible = part.loc[part.quality_valid_day]
            n_days = eligible.day.nunique()
            row[metric] = eligible.daily_value.mean() if n_days >= rule.min_days else np.nan
            row[metric + "__n_valid_days"] = n_days
            row[metric + "__n_bouts"] = int(eligible.n_usable_bouts.sum())
            row[metric + "__n_strides"] = int(eligible.n_strides_in_usable_bouts.sum())
        rows.append(row)
    return pd.DataFrame(rows)
