#!/usr/bin/env python3
"""Recompute saved sleep summaries into a new root, without rerunning signals."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from dare_wearables.wrist.sleep.refresh import refresh_saved_sleep
from dare_wearables.wrist.sleep.time_support import SleepMissingTimeOptions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True, help='Root containing participant/visit/sensor/sleep_circadian folders.')
    parser.add_argument('--output-root', type=Path, required=True, help='New isolated destination; existing roots are refused.')
    parser.add_argument('--participant-ids', nargs='+', required=True)
    parser.add_argument('--visit', default='T0')
    parser.add_argument('--sensor', default='Empatica')
    parser.add_argument('--sleep-subdir', default='sleep_circadian')
    parser.add_argument('--summary-only', action='store_true',
                        help='Copy only sleep-summary/support evidence and circadian metrics; omit large epoch tables.')
    parser.add_argument('--max-unknown-seconds', type=float, default=SleepMissingTimeOptions().max_seconds,
                        help='Inclusive cumulative unknown-time cap per SPT (default: 3600 seconds).')
    parser.add_argument('--max-unknown-fraction', type=float, default=None,
                        help='Optional legacy fraction cap; omitted by the current duration-only study policy.')
    parser.add_argument('--assume-missing-sleep', action=argparse.BooleanOptionalAction, default=True,
                        help='Assume within-cap unknown SPT time is sleep in summaries; retain observed-only audits.')
    args = parser.parse_args()
    refresh_saved_sleep(args.source_root, args.output_root, args.participant_ids, visit=args.visit,
        sensor=args.sensor, sleep_subdir=args.sleep_subdir,
        options={'max_seconds': args.max_unknown_seconds, 'max_fraction': args.max_unknown_fraction,
                 'assume_missing_sleep': args.assume_missing_sleep},
        summary_only=args.summary_only)
    print('Saved refreshed sleep summaries:', args.output_root)


if __name__ == '__main__':
    main()
