"""Refresh saved sleep metrics without calibration, classification or HR inference."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pandas as pd
from dare_wearables.common.time import parse_times

from .time_support import apply_sleep_time_support, SleepMissingTimeOptions, SLEEP_TIME_SUPPORT_POLICY

SUMMARY_REFRESH_FILES = frozenset({
    'sleep_output_all_guiders.csv', 'sleep_output.csv', 'sleep_output_hdcza.csv',
    'sleep_output_sleep_diary.csv', 'sleep_output_lower_back_tib.csv',
    'sleep_sib_in_guider_all.csv', 'sleep_unknown_time.csv', 'recording_info.csv',
    'sleep_nonwear_windows.csv', 'recording_window.json', 'circadian_metrics.csv',
})


def _hashes(folder, *, names=None):
    result = {}
    paths = folder.rglob('*') if names is None else (folder/name for name in sorted(names))
    for path in sorted(paths):
        if path.is_symlink():
            raise ValueError('Saved sleep folders must not contain symlinks.')
        if path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
            result[str(path.relative_to(folder))] = digest.hexdigest()
    return result


def _times(frame, columns):
    for name in columns:
        if name in frame:
            frame[name] = parse_times(frame[name], role='saved sleep support')
    return frame


def refresh_saved_sleep(source_root, output_root, participant_ids, *, visit='T0', sensor='Empatica',
                        sleep_subdir='sleep_circadian', options=None, summary_only=False):
    """Publish new isolated copies; a frozen cohort run is never edited in place."""
    source, output = Path(source_root).resolve(), Path(output_root).resolve()
    options = SleepMissingTimeOptions.from_mapping(options)
    participants = list(participant_ids)
    if not participants or len(set(participants)) != len(participants) or any(not isinstance(s, str) or not s.isdigit() for s in participants):
        raise ValueError('Supply explicit, unique numeric participant IDs.')
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Source and destination must be separate, nonoverlapping roots.')
    if output.exists():
        raise FileExistsError('Choose a new versioned sleep-summary output root.')
    for value in (visit, sensor, sleep_subdir):
        if not value or Path(value).name != value or value in {'.', '..'}:
            raise ValueError('Invalid recording folder component.')
    output.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    names = SUMMARY_REFRESH_FILES if summary_only else None
    with TemporaryDirectory(prefix='.sleep-summary-', dir=output.parent) as temp:
        stage = Path(temp)/'results'
        for participant in participants:
            relative = Path(participant)/visit/sensor/sleep_subdir
            original = source/relative
            before = _hashes(original, names=names)
            required = {'sleep_output_all_guiders.csv', 'sleep_unknown_time.csv', 'recording_info.csv'}
            if not required.issubset(before):
                raise ValueError(f'{participant}: missing saved bouts, unknown-time audit or recording metadata.')
            table = _times(pd.read_csv(original/'sleep_output_all_guiders.csv'), ['spt_start', 'spt_end'])
            has_spt = (table[['spt_start', 'spt_end']].notna().any().any()
                       or ('spt_found' in table and table.spt_found.astype(str).str.lower().isin({'true', '1'}).any()))
            if has_spt and 'sleep_sib_in_guider_all.csv' not in before:
                raise ValueError(f'{participant}: missing assigned sleep bouts for saved SPTs.')
            if not set(table.guider_source.dropna()).issubset({'HDCZA', 'sleep_diary', 'lower_back_tib'}):
                raise ValueError('Unknown sleep guider in saved outputs.')
            for name in ('TST', 'WASO', 'max_wake_gap', 'longest_bout', 'spt_dur', 'guider_dur', 'nonwear_dur_in_guider'):
                if name in table:
                    table[name] = pd.to_timedelta(table[name])
            unknown = _times(pd.read_csv(original/'sleep_unknown_time.csv'), ['start', 'end'])
            bouts_path = original/'sleep_sib_in_guider_all.csv'
            bouts = (_times(pd.read_csv(bouts_path), ['start', 'end']) if bouts_path.is_file()
                     else pd.DataFrame(columns=['night_id', 'guider_source', 'start', 'end']))
            if 'sleep_wake_algorithm' in table and table.sleep_wake_algorithm.eq('sleepnet').any():
                raise ValueError('This saved-summary refresh supports VH2015 only; SleepNet requires authoritative epochs for every guider.')
            updated = apply_sleep_time_support(table, unknown, sleep_bouts=bouts, options=options)
            for name in ('spt_start', 'spt_end', 'night_id', 'guider_source'):
                pd.testing.assert_series_equal(updated[name], table[name])
            destination = stage/relative
            if summary_only:
                destination.mkdir(parents=True)
                for name in before:
                    shutil.copy2(original/name, destination/name)
            else:
                shutil.copytree(original, destination)
            updated.to_csv(destination/'sleep_output_all_guiders.csv', index=False)
            for guider in ('HDCZA', 'sleep_diary', 'lower_back_tib'):
                subset = updated.loc[updated.guider_source.eq(guider)]
                subset.to_csv(destination/f'sleep_output_{guider.lower().replace(" ", "_")}.csv', index=False)
            updated.loc[updated.guider_source.eq('HDCZA')].to_csv(destination/'sleep_output.csv', index=False)
            info = pd.read_csv(destination/'recording_info.csv')
            info['sleep_time_support_policy'] = SLEEP_TIME_SUPPORT_POLICY
            info['sleep_missing_max_seconds'], info['sleep_missing_max_fraction'] = options.max_seconds, options.max_fraction
            info['sleep_missing_fraction_limit_enabled'] = options.max_fraction is not None
            info['sleep_missing_assume_sleep'] = options.assume_missing_sleep
            info.to_csv(destination/'recording_info.csv', index=False)
            if _hashes(original, names=names) != before:
                raise ValueError('Saved source outputs changed during the refresh.')
            report = dict(participant=participant, source=str(original), source_hashes=before,
                          refreshed_hashes=_hashes(destination), sleep_boundaries_changed=False,
                          assigned_bouts_source='saved' if bouts_path.is_file() else 'not_required_no_spt',
                          statuses=updated.time_support_status.value_counts().to_dict())
            reports.append(report)
        for report in reports:
            if _hashes(Path(report['source']), names=names) != report['source_hashes']:
                raise ValueError('Saved source outputs changed before publication.')
        manifest = dict(policy=SLEEP_TIME_SUPPORT_POLICY, options=asdict(options), source_root=str(source),
                        participant_processing_executed=False, model_inference_executed=False,
                        summary_only=summary_only,
                        scope='Saved sleep-summary derivatives; rebuild sleep/combined aggregates separately.', recordings=reports)
        (stage/'sleep_summary_refresh.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if output.exists():
            raise FileExistsError('Destination appeared during the refresh; existing outputs are preserved.')
        stage.rename(output)
    return manifest
