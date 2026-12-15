"""Daytime HR must not bridge missing or duplicate sleep nights."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from dare_wearables.aggregation.heart_rate import (
    _daytime_period_status,
    aggregate_heart_rate,
    aggregate_participant_heart_rate,
)


def fixture_times(*args, **kwargs):
    value = pd.to_datetime(*args, **kwargs)
    if isinstance(value, pd.DatetimeIndex) and value.tz is None:
        return value.tz_localize("Europe/Rome")
    if isinstance(value, pd.Series) and value.dt.tz is None:
        return value.dt.tz_localize("Europe/Rome")
    return value


def fixture_timestamp(*args, **kwargs):
    value = pd.Timestamp(*args, **kwargs)
    return value.tz_localize("Europe/Rome") if value.tz is None else value


def fixture_range(*args, **kwargs):
    value = pd.date_range(*args, **kwargs)
    return value.tz_localize("Europe/Rome") if value.tz is None else value


class HeartRateDaytimeTests(unittest.TestCase):
    def test_selected_sleep_windows_can_live_in_separate_hrv_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);wrist=root/'wrist';hrv=root/'hrv'
            _,windows=self.write_inputs(wrist,[
                ('2024-01-01 22:00','2024-01-02 06:00'),
                ('2024-01-02 22:00','2024-01-03 06:00'),
                ('2024-01-03 22:00','2024-01-04 06:00')])
            expected,expected_nights=aggregate_heart_rate(wrist,recruitment_tracker_path=None,time_shift_seconds=0)
            destination=hrv/windows.relative_to(wrist)
            destination.parent.mkdir(parents=True)
            windows.replace(destination)
            absent,_=aggregate_heart_rate(wrist,recruitment_tracker_path=None,time_shift_seconds=0)
            self.assertTrue(absent.empty)
            actual,nights=aggregate_heart_rate(wrist,sleep_windows_root=hrv,recruitment_tracker_path=None,time_shift_seconds=0)
            pd.testing.assert_frame_equal(actual,expected)
            pd.testing.assert_frame_equal(nights,expected_nights)

    def write_inputs(self, root, windows):
        hr_dir = root / "7/T0/Empatica/beliefppg"
        sleep_dir = root / "7/T0/Empatica/hrv"
        hr_dir.mkdir(parents=True)
        sleep_dir.mkdir(parents=True)
        sleep = pd.DataFrame(windows, columns=["spt_start", "spt_end"])
        sleep = sleep.apply(fixture_times)
        sleep.insert(0, "night_id", np.arange(1, len(sleep) + 1))
        # Deliberately use IDs with no gaps, as the real selector does even
        # when a calendar night is missing. Include HR during that missing night.
        index = fixture_range(sleep.spt_start.min(), sleep.spt_end.max(), freq="2s")
        hr = pd.DataFrame({"hr": 80.0}, index=index)
        for row in sleep.itertuples(index=False):
            hr.loc[(index >= row.spt_start) & (index <= row.spt_end), "hr"] = 60.0
        hr_path = hr_dir / "hr_belief.csv"
        sleep_path = sleep_dir / "hrv_sleep_windows_selected.csv"
        hr.to_csv(hr_path)
        # The loader must sort input rows before forming periods.
        sleep.iloc[::-1].to_csv(sleep_path, index=False)
        return hr_path, sleep_path

    def participant(self, hr_path, sleep_path):
        return aggregate_participant_heart_rate(
            "7", "T0", hr_path, sleep_path,
            recruitment_tracker=pd.DataFrame(), time_shift_seconds=0,
        )

    def test_missing_night_is_rejected_and_next_consecutive_pair_recovers(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = self.write_inputs(Path(folder), [
                ("2024-01-01 22:00", "2024-01-02 06:00"),
                ("2024-01-03 22:00", "2024-01-04 06:00"),
                ("2024-01-04 22:00", "2024-01-05 06:00"),
            ])
            result = self.participant(*paths)
        self.assertEqual(result.day_period_status.tolist(), [
            "no_previous_night", "nonconsecutive_nights", "eligible",
        ])
        self.assertTrue(result.loc[:1, ["median_hr_day", "hr_dip_pct"]].isna().all().all())
        self.assertEqual(result.loc[1, "day_start"], fixture_timestamp("2024-01-02 06:00"))
        self.assertEqual(result.loc[1, "day_end"], fixture_timestamp("2024-01-03 22:00"))
        self.assertEqual(result.loc[2, "median_hr_day"], 80.0)
        self.assertEqual(result.loc[2, "hr_dip_pct"], 25.0)
        self.assertTrue(result.median_hr_night.eq(60.0).all())

    def test_consecutive_nights_allow_sleep_onset_on_either_side_of_midnight(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = self.write_inputs(Path(folder), [
                ("2024-01-01 23:00", "2024-01-02 07:00"),
                ("2024-01-03 01:00", "2024-01-03 08:00"),
                ("2024-01-03 23:00", "2024-01-04 07:00"),
            ])
            result = self.participant(*paths)
        self.assertEqual(result.day_period_status.tolist(), [
            "no_previous_night", "eligible", "eligible",
        ])
        self.assertTrue(result.loc[1:, "median_hr_day"].eq(80.0).all())
        self.assertTrue(result.loc[1:, "hr_dip_pct"].eq(25.0).all())

    def test_two_windows_in_the_same_night_do_not_form_a_daytime_period(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = self.write_inputs(Path(folder), [
                ("2024-01-01 22:00", "2024-01-01 23:00"),
                ("2024-01-02 02:00", "2024-01-02 07:00"),
            ])
            result = self.participant(*paths)
        self.assertEqual(result.loc[1, "day_period_status"], "nonconsecutive_nights")
        self.assertTrue(pd.isna(result.loc[1, "median_hr_day"]))
        self.assertTrue(pd.isna(result.loc[1, "hr_dip_pct"]))
        self.assertEqual(result.loc[1, "median_hr_night"], 60.0)

    def test_daytime_interval_boundaries(self):
        previous_start = fixture_timestamp("2024-01-01 12:00")
        previous_end = fixture_timestamp("2024-01-01 13:00")
        for start, expected in [
            ("2024-01-01 12:30", "nonpositive_interval"),
            ("2024-01-01 13:00", "nonpositive_interval"),
            ("2024-01-02 12:59:59", "eligible"),
            ("2024-01-02 13:00", "interval_at_least_24h"),
            ("2024-01-02 13:00:01", "interval_at_least_24h"),
        ]:
            with self.subTest(start=start):
                self.assertEqual(_daytime_period_status(
                    previous_start, previous_end, fixture_timestamp(start),
                ), expected)

    def test_nonconsecutive_nights_are_rejected_even_when_gap_is_under_24h(self):
        self.assertEqual(_daytime_period_status(
            fixture_timestamp("2024-01-01 22:00"),
            fixture_timestamp("2024-01-02 14:00"),
            fixture_timestamp("2024-01-03 13:00"),
        ), "nonconsecutive_nights")

    def test_local_nights_remain_consecutive_across_both_dst_transitions(self):
        for start, end, next_start in [
            ("2024-03-30 23:00", "2024-03-31 07:00", "2024-03-31 23:00"),
            ("2024-10-26 23:00", "2024-10-27 07:00", "2024-10-27 23:00"),
        ]:
            with self.subTest(start=start):
                timestamps = [fixture_timestamp(value, tz="Europe/Rome") for value in (start, end, next_start)]
                self.assertEqual(_daytime_period_status(*timestamps), "eligible")

    def test_rejected_periods_reduce_day_and_pair_counts_before_minimum_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_inputs(root, [
                ("2024-01-01 22:00", "2024-01-02 06:00"),
                ("2024-01-02 22:00", "2024-01-03 06:00"),
                ("2024-01-04 22:00", "2024-01-05 06:00"),
                ("2024-01-05 22:00", "2024-01-06 06:00"),
            ])
            subject, nights = aggregate_heart_rate(root, recruitment_tracker_path=None, time_shift_seconds=0)
        row = subject.iloc[0]
        self.assertEqual(row.hr_n_valid_days, 2)
        self.assertEqual(row.hr_dip_n_valid_pairs, 2)
        self.assertEqual(row.hr_n_valid_nights, 4)
        self.assertTrue(pd.isna(row.median_hr_day))
        self.assertTrue(pd.isna(row.hr_dip_pct))
        self.assertEqual(row.median_hr_night, 60.0)
        self.assertEqual(nights.day_period_status.eq("nonconsecutive_nights").sum(), 1)


if __name__ == "__main__":
    unittest.main()
