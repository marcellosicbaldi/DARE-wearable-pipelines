"""Strict diary validation with an audit row for every supplied night."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def subject_token(value: object) -> str:
    """Match numeric folder identifiers without losing leading-zero equivalence."""
    token = str(value).strip()
    if not re.fullmatch(r"\d+(?:\.0+)?", token):
        raise ValueError("Participant identifiers must contain digits only.")
    return str(int(token.split(".")[0]))


def local_timestamp(value: object, timezone: str) -> pd.Timestamp:
    """Resolve aware instants; reject ambiguous/nonexistent naive clock times."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("Missing timestamp.")
    return ts.tz_localize(timezone, ambiguous="raise", nonexistent="raise") if ts.tz is None else ts.tz_convert(timezone)


def load_diary_windows(path: str | Path, *, visits=("T0",), timezone="Europe/Rome",
                       subject_col="subject", visit_col="visit", start_col="diary_start",
                       end_col="diary_end", max_window_hours=24.0) -> pd.DataFrame:
    """Use each bedtime/wake pair directly, without SIB/HDCZA boundary adjustment.

    Duplicate and overlapping windows are flagged, not silently deduplicated.
    Night IDs refer to the CSV data-row number (one-based, excluding header).
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {subject_col, visit_col, start_col, end_col}
    if not required.issubset(raw):
        raise ValueError(f"Diary is missing columns: {sorted(required - set(raw))}")
    rows = []
    for number, row in enumerate(raw.to_dict("records"), 1):
        visit = row[visit_col].strip()
        if visit not in visits:
            continue
        item = dict(subject=row[subject_col].strip(), visit=visit, night_id=f"night_{number:05d}",
                    source_row=number, diary_start_raw=row[start_col], diary_end_raw=row[end_col],
                    diary_start=pd.NaT, diary_end=pd.NaT, duration_hours=float("nan"),
                    extended_length=False, eligible=False, reason="invalid_subject")
        try:
            item["subject"] = subject_token(item["subject"])
        except ValueError:
            rows.append(item)
            continue
        if not row[start_col].strip() or not row[end_col].strip():
            item["reason"] = "missing_diary_boundary"
        else:
            try:
                start = local_timestamp(row[start_col], timezone)
                end = local_timestamp(row[end_col], timezone)
                hours = (end - start).total_seconds() / 3600
                item.update(diary_start=start, diary_end=end, duration_hours=hours, extended_length=hours > 10)
                if hours <= 0:
                    item["reason"] = "nonpositive_diary_duration"
                elif hours > max_window_hours:
                    item["reason"] = "diary_exceeds_max_window_hours"
                else:
                    item.update(eligible=True, reason="eligible")
            except (ValueError, TypeError, OverflowError) as exc:
                item["reason"] = f"invalid_diary_timestamp:{type(exc).__name__}"
            except Exception as exc:
                # Pandas timezone exceptions are not all ValueError subclasses.
                if type(exc).__name__ not in {"AmbiguousTimeError", "NonExistentTimeError"}:
                    raise
                item["reason"] = f"invalid_diary_timestamp:{type(exc).__name__}"
        rows.append(item)
    columns = ["subject", "visit", "night_id", "source_row", "diary_start_raw", "diary_end_raw",
               "diary_start", "diary_end", "duration_hours", "extended_length", "eligible", "reason"]
    result = pd.DataFrame(rows, columns=columns)
    if result.empty:
        return result
    # Compare every initially valid interval, including already flagged duplicates.
    candidates = result.loc[result.eligible].copy()
    for _, group in candidates.groupby(["subject", "visit"]):
        ordered = group.sort_values("diary_start")
        active = []
        for idx, row in ordered.iterrows():
            active = [(i, end) for i, end in active if end > row.diary_start]
            for previous, _ in active:
                result.loc[[previous, idx], ["eligible", "reason"]] = [False, "overlapping_diary_windows"]
            active.append((idx, row.diary_end))
    return result
