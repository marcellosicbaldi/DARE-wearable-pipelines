import unittest

import pandas as pd

from dare_wearables.aggregation.sleep import sleep_assumption_summary


class SleepAssumptionAggregationTests(unittest.TestCase):
    def test_assumptions_use_same_wear_valid_nights_as_point_estimates(self):
        audit = pd.DataFrame({
            "subject": ["6052"] * 3, "visit": ["T0"] * 3, "guider_source": ["sleep_diary"] * 3,
            "sleep_wear_valid": [True, True, False], "assumed_sleep_seconds": [60., 120., 3600.],
            "unknown_time_seconds": [60., 120., 3600.],
            "sleep_point_estimate_basis": ["missing_as_sleep"] * 3,
            "observed_tst": ["6h", "7h", "1h"], "observed_wake": ["20min", "40min", "2h"],
            "sleep_time_support_policy": ["sleep-bounded-unknown-v4"] * 3,
        })
        original = audit.copy(deep=True)
        row = sleep_assumption_summary(audit).iloc[0]
        self.assertEqual(row.n_wear_valid_nights, 2)
        self.assertEqual(row.n_assumed_sleep_nights, 2)
        self.assertEqual(row.assumed_sleep_minutes_total, 3.)
        self.assertEqual(row.unknown_minutes_total, 3.)
        self.assertEqual(row.observed_tst_mean_min, 390.)
        self.assertEqual(row.observed_tst_median_min, 390.)
        self.assertEqual(row.observed_waso_mean_min, 30.)
        self.assertEqual(row.observed_waso_median_min, 30.)
        self.assertTrue(row.assumption_metadata_available)
        pd.testing.assert_frame_equal(audit, original)

    def test_legacy_absence_is_unknown_rather_than_no_assumption(self):
        audit = pd.DataFrame({"subject": ["0010"], "visit": ["T0"], "guider_source": ["HDCZA"],
                              "sleep_wear_valid": [True]})
        row = sleep_assumption_summary(audit).iloc[0]
        self.assertFalse(row.assumption_metadata_available)
        self.assertTrue(pd.isna(row.assumed_sleep_minutes_total))


if __name__ == "__main__":
    unittest.main()
