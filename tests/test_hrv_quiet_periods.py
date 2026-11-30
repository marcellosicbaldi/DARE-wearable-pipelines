import unittest

import pandas as pd

from dare_wearables.wrist.heart_rate_variability.quiet_periods import build_quiet_periods


class QuietPeriodTests(unittest.TestCase):
    def test_full_movement_segment_has_no_quiet_periods(self):
        for timezone in [None, 'Europe/Rome']:
            with self.subTest(timezone=timezone):
                start = pd.Timestamp('2024-01-01', tz=timezone)
                end = start + pd.Timedelta(minutes=5)
                bursts = pd.DataFrame({'start': [start], 'end': [end + pd.Timedelta(seconds=1)]})
                quiet = build_quiet_periods(start, end, bursts)
                self.assertTrue(quiet.empty)
                self.assertEqual(list(quiet), ['start', 'end', 'duration_s'])
                self.assertEqual(quiet.start.dtype, pd.DatetimeIndex([start]).dtype)

    def test_remaining_quiet_intervals_keep_original_boundaries(self):
        start = pd.Timestamp('2024-01-01', tz='Europe/Rome')
        end = start + pd.Timedelta(minutes=5)
        bursts = pd.DataFrame({'start': [start + pd.Timedelta(minutes=1)],
                               'end': [start + pd.Timedelta(minutes=3)]})
        quiet = build_quiet_periods(start, end, bursts)
        self.assertEqual(quiet.duration_s.tolist(), [60., 120.])
        self.assertEqual(quiet.start.tolist(), [start, bursts.end.iloc[0]])
        self.assertEqual(quiet.end.tolist(), [bursts.start.iloc[0], end])


if __name__ == '__main__':
    unittest.main()
