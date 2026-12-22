"""Diary-first selection of distinct local nights, before participant summaries."""
from __future__ import annotations

from datetime import timedelta
import numpy as np
import pandas as pd

from ..common.time import LOCAL_ZONE, parse_times
from .sleep_selection import SLEEP_SELECTION_FIELDS

NIGHTLY_SLEEP_POLICY = 'nightly-diary-hdcza-v1'
NIGHTLY_METADATA = (
    'sleep_selection_policy', 'sleep_n_selected_nights', 'sleep_n_diary_nights',
    'sleep_n_hdcza_nights',
    *(target + '_n_valid_nights' for target in SLEEP_SELECTION_FIELDS.values()),
)


def select_sleep_nights(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select one eligible SPT per Rome noon-to-noon night, never average conflicts.

    The civil date containing SPT start after local noon identifies the night.
    Identical repeated rows collapse; conflicting same-source candidates for a
    night are unavailable, permitting an unambiguous other-source fallback.
    Across dates, overlapping diary candidates are quarantined symmetrically;
    eligible diary takes precedence over overlapping HDCZA. Same-priority
    overlaps are quarantined, rather than picking by input order.
    Existing wear/metric availability flags are consumed, never recomputed.
    """
    required = {'subject', 'visit', 'guider_source', 'spt_start', 'spt_end', 'sleep_wear_valid'}
    if missing := required.difference(candidates):
        raise ValueError(f'Nightly sleep selection requires {sorted(missing)}')
    out = candidates.copy().reset_index(drop=True)
    if out[['subject', 'visit']].isna().any().any():
        raise ValueError('Nightly candidates require subject and visit keys.')
    out['candidate_row'] = np.arange(len(out))
    source = out.guider_source.astype('string').str.strip().str.lower()
    out['selected_source'] = source.map({'sleep_diary': 'sleep_diary', 'hdcza': 'HDCZA'})
    for column in ('spt_start', 'spt_end'):
        out[column] = parse_times(out[column], naive_zone=LOCAL_ZONE, role='nightly sleep SPT', errors='coerce')
    def true(values):
        return values.astype('string').str.lower().isin(['true', '1', '1.0', 'yes'])
    eligible = (out.selected_source.notna() & true(out.sleep_wear_valid)
                & out.spt_start.notna() & out.spt_end.gt(out.spt_start))
    for column in ('spt_found', 'sleep_metrics_available'):
        if column in out:
            eligible &= true(out[column])
    if 'sleep_metrics_available' not in out and 'sleep_metrics_complete' in out:
        eligible &= true(out.sleep_metrics_complete)
    local = out.spt_start.dt.tz_convert(LOCAL_ZONE)
    # An empty Series.map retains the timezone-aware input dtype. Civil dates
    # must stay objects so an empty input also produces naive noon strings.
    dates = pd.Series([t.date() - timedelta(days=int(t.hour < 12)) if pd.notna(t) else None
                       for t in local], index=out.index, dtype=object)
    out['night_date'] = dates.map(lambda d: d.isoformat() if d is not None else pd.NA)
    for name, shift in [('night_start', 0), ('night_end', 1)]:
        out[name] = pd.to_datetime(dates.map(lambda d: str(d + timedelta(days=shift)) + ' 12:00:00'
                                            if d is not None else None)).dt.tz_localize(LOCAL_ZONE).dt.tz_convert('UTC')
    out['selection_status'] = np.where(eligible, 'candidate', 'ineligible')
    ignored = {'candidate_row', 'night_id', '_guider_source', 'selection_status'}
    compare = [c for c in out if c not in ignored and not c.startswith('source_')]
    for _, group in out[eligible].groupby(['subject', 'visit', 'night_date', 'selected_source'], sort=True):
        unique = group.drop_duplicates(subset=compare)
        if len(unique) > 1:
            out.loc[group.index, 'selection_status'] = 'conflicting_same_source_night'
        else:
            out.loc[group.index[1:], 'selection_status'] = 'identical_duplicate'
    selected = []
    for _, recording in out.groupby(['subject', 'visit'], sort=True):
        accepted = []
        for label in ('sleep_diary', 'HDCZA'):
            pool = recording[(recording.selected_source == label)
                             & out.loc[recording.index, 'selection_status'].eq('candidate')]
            blocked = []
            for idx, row in pool.iterrows():
                if any(out.loc[j, 'night_date'] == row.night_date for j in accepted):
                    out.loc[idx, 'selection_status'] = 'diary_preferred'
                elif any(row.spt_start < out.loc[j, 'spt_end'] and row.spt_end > out.loc[j, 'spt_start']
                         for j in accepted):
                    out.loc[idx, 'selection_status'] = 'overlaps_preferred_diary'
                else:
                    blocked.append(idx)
            conflicts = set()
            for i, idx in enumerate(blocked):
                for other in blocked[i+1:]:
                    if out.loc[idx, 'spt_start'] < out.loc[other, 'spt_end'] and out.loc[idx, 'spt_end'] > out.loc[other, 'spt_start']:
                        conflicts.update([idx, other])
            out.loc[list(conflicts), 'selection_status'] = 'conflicting_overlapping_nights'
            accepted.extend(idx for idx in blocked if idx not in conflicts)
        out.loc[accepted, 'selection_status'] = 'selected'
        selected.extend(accepted)
    chosen = out.loc[selected].sort_values(['subject', 'visit', 'night_start']).reset_index(drop=True)
    if chosen.duplicated(['subject', 'visit', 'night_date']).any():
        raise AssertionError('A local night was selected twice.')
    return chosen, out


def aggregate_selected_sleep(selected: pd.DataFrame, subjects: pd.DataFrame, *, method='mean', min_nights=3):
    """Aggregate nightly measurements directly; every metric has its own gate."""
    from .sleep import TIME_OF_DAY_COLUMNS, DURATION_MIN_COLUMNS, NUMERIC_SLEEP_COLUMNS, _aggregate_clock_hours
    if method not in ('mean', 'median'):
        raise ValueError('Choose mean or median.')
    if min_nights < 1:
        raise ValueError('min_nights must be positive.')
    rows = []
    for subject, visit in subjects[['subject', 'visit']].drop_duplicates().itertuples(index=False, name=None):
        nights = selected[selected.subject.eq(subject) & selected.visit.eq(visit)]
        n_diary = int(nights.selected_source.eq('sleep_diary').sum())
        n_hdcza = int(nights.selected_source.eq('HDCZA').sum())
        source = 'mixed' if n_diary and n_hdcza else 'sleep_diary' if n_diary else 'HDCZA' if n_hdcza else pd.NA
        row = dict(subject=subject, visit=visit, sleep_source=source,
                   sleep_selection_policy=NIGHTLY_SLEEP_POLICY, sleep_n_valid_nights=len(nights),
                   sleep_n_selected_nights=len(nights), sleep_n_diary_nights=n_diary, sleep_n_hdcza_nights=n_hdcza)
        for suffix, target in SLEEP_SELECTION_FIELDS.items():
            values = pd.Series(np.nan, index=nights.index, dtype=float)
            column = next((c for c, s in {**TIME_OF_DAY_COLUMNS, **DURATION_MIN_COLUMNS, **NUMERIC_SLEEP_COLUMNS}.items() if s == suffix), None)
            if column == 'spt_dur':
                values = (nights.spt_end - nights.spt_start).dt.total_seconds()/60.
            elif column in nights:
                if column in TIME_OF_DAY_COLUMNS:
                    timestamps = parse_times(nights[column], naive_zone=LOCAL_ZONE, role='selected sleep clocks', errors='coerce')
                    valid = timestamps.notna()
                    value = _aggregate_clock_hours(nights.loc[valid, column], method) if valid.sum() >= min_nights else np.nan
                    row[target + '_n_valid_nights'] = int(valid.sum())
                    row[target] = value
                    continue
                if column in DURATION_MIN_COLUMNS:
                    values = pd.to_timedelta(nights[column], errors='coerce').dt.total_seconds()/60.
                else:
                    values = pd.to_numeric(nights[column], errors='coerce')
            valid = np.isfinite(values) & values.ge(0)
            row[target + '_n_valid_nights'] = int(valid.sum())
            row[target] = float(getattr(values[valid], method)()) if valid.sum() >= min_nights else np.nan
        for source_column, target in [('assumed_sleep_seconds', 'sleep_assumed_sleep_minutes_total')]:
            values = pd.to_numeric(nights.get(source_column, pd.Series(np.nan, index=nights.index)), errors='coerce')
            known = len(nights) > 0 and values.notna().all()
            row[target] = float(values.sum())/60. if known else np.nan
            row['sleep_n_assumed_sleep_nights'] = int(values.gt(0).sum()) if known else np.nan
        for column, target in [('sleep_time_support_policy', 'sleep_time_support_policy'),
                               ('sleep_missing_max_seconds', 'sleep_missing_max_seconds'),
                               ('sleep_missing_assume_sleep', 'sleep_missing_assume_sleep')]:
            values = nights[column].dropna().unique() if column in nights else []
            if len(values) > 1:
                raise ValueError(f'Mixed {column} policies in selected sleep.')
            row[target] = values[0] if len(values) else pd.NA
        rows.append(row)
    return pd.DataFrame(rows)


def attach_selected_sleep(frame, selected_summary):
    """Replace primary columns with a keyed nightly summary, retaining other fields."""
    fields = [c for c in selected_summary if c.startswith('sleep_')]
    return frame.drop(columns=fields, errors='ignore').merge(
        selected_summary[['subject', 'visit', *fields]], on=['subject', 'visit'], how='left', validate='one_to_one')
