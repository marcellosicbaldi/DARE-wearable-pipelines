"""Participant-level priority, QC ordering and elapsed SPT duration."""
import unittest

import numpy as np
import pandas as pd

from dare_wearables.aggregation.analysis_exclusions import AnalysisExclusions, apply_analysis_exclusions
from dare_wearables.aggregation.minimum_data import apply_minimum_observations
from dare_wearables.aggregation.sleep import _aggregate_spt_duration_minutes
from dare_wearables.aggregation.sleep_selection import add_prioritized_sleep


class SleepSelectionTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "group": ["BO"]*5, "subject": [str(900001+i) for i in range(5)], "visit": ["T0"]*5,
            "sleep_diary_tst_min": [420., np.nan, 410., np.nan, 0.],
            "sleep_diary_n_valid_nights": [3, 0, 2, 0, 3],
            "hdcza_tst_min": [450., 460., 470., np.nan, 480.],
            "hdcza_n_valid_nights": [6, 4, 5, 0, 6],
            "sleep_diary_waso_min": [np.nan, np.nan, 20., np.nan, 0.],
            "hdcza_waso_min": [30., 35., 40., np.nan, 50.],
            "sleep_diary_spt_duration_min": [480., np.nan, 490., np.nan, 5.],
            "hdcza_spt_duration_min": [510., 520., 530., np.nan, 540.],
            "hdcza_spt_start_clock_h": [23., 23.5, 22., np.nan, 0.],
            "lower_back_tst_min": [600.]*5, "lower_back_n_valid_nights": [6]*5,
        })

    def test_priority_is_per_participant_after_qc_and_zero_is_not_missing(self):
        f = self.frame()
        before = f.copy(deep=True)
        out = apply_minimum_observations(f)
        self.assertEqual(out.sleep_source.dropna().tolist(), ['sleep_diary', 'HDCZA', 'HDCZA', 'sleep_diary'])
        np.testing.assert_allclose(out.sleep_tst_min, [420,460,470,np.nan,0], equal_nan=True)
        np.testing.assert_allclose(out.sleep_n_valid_nights, [3,4,5,np.nan,3], equal_nan=True)
        np.testing.assert_allclose(out.sleep_spt_duration_min, [480,520,530,np.nan,5], equal_nan=True)
        self.assertTrue(pd.isna(out.sleep_source.iloc[3]))
        # A missing field in the selected diary block does not borrow HDCZA.
        self.assertTrue(pd.isna(out.sleep_waso_min.iloc[0]))
        pd.testing.assert_frame_equal(f, before)

    def test_manual_exclusions_cannot_be_bypassed_by_fallback(self):
        f = self.frame().iloc[:2].copy()
        f['group'] = 'RA'
        f['sleep_quality_clinical'] = [2., 3.]
        f = add_prioritized_sleep(f)
        out = apply_analysis_exclusions(f, exclusions=AnalysisExclusions(sleep_circadian_ids=('900002',)))
        self.assertTrue(pd.isna(out.sleep_source.iloc[1]))
        self.assertTrue(pd.isna(out.sleep_tst_min.iloc[1]))
        self.assertTrue(pd.isna(out.sleep_spt_duration_min.iloc[1]))
        self.assertEqual(out.sleep_circadian_exclusion.iloc[1], 1)
        self.assertEqual(out.sleep_quality_clinical.iloc[1], 3.)

    def test_source_clocks_are_available_before_final_omission_and_reruns_are_idempotent(self):
        f = self.frame()
        out = apply_analysis_exclusions(f, exclusions=AnalysisExclusions())
        self.assertNotIn('hdcza_spt_start_clock_h', out)
        self.assertEqual(out.sleep_spt_start_clock_h.iloc[1], 23.5)
        pd.testing.assert_frame_equal(out, apply_analysis_exclusions(out, exclusions=AnalysisExclusions()))
        pd.testing.assert_frame_equal(out, apply_minimum_observations(out))
        out.loc[1, 'hdcza_n_valid_nights'] = 2
        masked = apply_minimum_observations(out)
        self.assertTrue(pd.isna(masked.sleep_source.iloc[1]))
        self.assertTrue(pd.isna(masked.sleep_spt_start_clock_h.iloc[1]))

    def test_missing_counts_are_not_accepted_as_support(self):
        f = self.frame().iloc[:1].drop(columns='sleep_diary_n_valid_nights')
        with self.assertRaisesRegex(ValueError, 'no usable sleep_diary_n_valid_nights'):
            apply_minimum_observations(f)

    def test_spt_duration_uses_dates_before_mean_or_median(self):
        f = pd.DataFrame({'spt_start': ['2024-01-01 23:00:00','2024-01-02 22:00:00','2024-01-03 23:00:00'],
                          'spt_end': ['2024-01-02 07:00:00','2024-01-03 07:00:00','2024-01-04 10:00:00'],
                          'spt_dur': ['0 days 01:00:00']*3})
        self.assertAlmostEqual(_aggregate_spt_duration_minutes(f, 'mean'), 560.)
        self.assertEqual(_aggregate_spt_duration_minutes(f, 'median'), 540.)
        self.assertTrue(pd.isna(_aggregate_spt_duration_minutes(f.assign(spt_end=f.spt_start), 'mean')))

    def test_legacy_duration_is_used_when_date_columns_are_absent(self):
        f = pd.DataFrame({'spt_dur': ['0 days 08:00:00','0 days 10:00:00',None]})
        self.assertEqual(_aggregate_spt_duration_minutes(f, 'mean'), 540.)
        self.assertTrue(pd.isna(_aggregate_spt_duration_minutes(pd.DataFrame(), 'mean')))


if __name__ == '__main__':
    unittest.main()
