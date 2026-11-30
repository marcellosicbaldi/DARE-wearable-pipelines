"""Support counts must describe the bouts that actually enter each DMO."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from dare_wearables.aggregation.gait_support import (
    GaitQualityRule, assess_daily_support, summarize_quality_support,
    SUPPORT_RULE_COLUMN, SUPPORT_RULE_VERSION,
)
from dare_wearables.aggregation.minimum_data import apply_minimum_observations
from dare_wearables.lower_back.gait.daily import aggregate_bouts
from fallspredict_gp_pipeline.aggregation.gait import write_gait_exports


SPEED = "wb_30__walking_speed_mps__avg"
CADENCE = "wb_30__cadence_spm__avg"
P90 = "wb_30__walking_speed_mps__p90"
CV = "wb_30__walking_speed_mps__var"


def bouts_for_days(counts):
    rows = []
    for day, count in enumerate(counts, 1):
        for i in range(count):
            rows.append({"day": day, "start": i * 4000, "end": i * 4000 + 3100,
                         "duration_s": 31., "n_strides": 30, "stride_duration_s": 1.1,
                         "cadence_spm": 100., "stride_length_m": 1.1,
                         "walking_speed_mps": .8 + i * .001, "n_raw_initial_contacts": 60,
                         "n_turns": 0})
    return pd.DataFrame(rows)


def days_for_bouts(bouts, days=3):
    rows = []
    for day in range(1, days + 1):
        b = bouts.loc[bouts.day.eq(day)].drop(columns="day").copy()
        b.index.name = "wb_id"
        a = aggregate_bouts(b, cohort="HA", sensor_height_m=1., participant_height_m=1.7)
        a["day"] = day
        a["hours"], a["nonwear_time_minutes"], a["valid_hours"] = 20., 0., 20.
        a["valid_day"], a["processing_status"] = True, "completed"
        a["step_count"] = len(b) * 60
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def audit_for(bouts, days, features):
    a = assess_daily_support(bouts, days, features, cohort="HA", height_m=1.7, rule=GaitQualityRule())
    a["subject"], a["visit"] = "900001", "T0"
    return a


class GaitQualitySupportTests(unittest.TestCase):
    def test_exact_bout_and_day_boundaries_and_equal_day_weights(self):
        b = bouts_for_days([9, 10, 20, 10])
        b.loc[b.day.eq(4), "walking_speed_mps"] = 1.2
        d = days_for_bouts(b, 4)
        a = audit_for(b, d, [SPEED, P90, CV])
        self.assertEqual(a[a.metric.eq(SPEED)].quality_valid_day.tolist(), [False, True, True, True])
        s = summarize_quality_support(a, GaitQualityRule()).iloc[0]
        self.assertAlmostEqual(s[SPEED], d.loc[d.day.isin([2, 3, 4]), SPEED].mean())
        self.assertEqual(s[SPEED + "__n_valid_days"], 3)
        self.assertEqual(s[SPEED + "__n_bouts"], 40)
        self.assertEqual(s[SPEED + "__n_strides"], 1200)
        self.assertEqual(s[P90 + "__n_valid_days"], 1)
        self.assertTrue(pd.isna(s[P90]))
        self.assertTrue(pd.isna(s[CV]))

    def test_dependent_plausibility_masks_are_metric_specific(self):
        b = bouts_for_days([10, 10, 10])
        b.loc[b.index[0], "stride_length_m"] = 100.
        d = days_for_bouts(b)
        a = audit_for(b, d, [SPEED, CADENCE])
        first = a[a.day.eq(1)].set_index("metric")
        self.assertEqual(first.loc[SPEED, "n_usable_bouts"], 9)
        self.assertEqual(first.loc[CADENCE, "n_usable_bouts"], 10)
        s = summarize_quality_support(a, GaitQualityRule()).iloc[0]
        self.assertTrue(pd.isna(s[SPEED]))
        self.assertTrue(np.isfinite(s[CADENCE]))

    def test_duration_categories_match_mobgap_boundaries(self):
        b = bouts_for_days([30])
        b["duration_s"] = [10.] * 10 + [30.] * 10 + [30.01] * 10
        d = days_for_bouts(b, 1)
        short = "wb_10_30__walking_speed_mps__avg"
        a = audit_for(b, d, [short, SPEED]).set_index("metric")
        self.assertEqual(a.loc[short, "n_usable_bouts"], 10)
        self.assertEqual(a.loc[SPEED, "n_usable_bouts"], 10)

    def test_invalid_wear_day_does_not_contribute_despite_many_bouts(self):
        b = bouts_for_days([20, 20, 20])
        d = days_for_bouts(b)
        d.loc[0, ["valid_day", "valid_hours"]] = [False, 16.]
        a = audit_for(b, d, [SPEED])
        self.assertEqual(a.reason.iloc[0], "invalid_wear_day")
        s = summarize_quality_support(a, GaitQualityRule()).iloc[0]
        self.assertEqual(s[SPEED + "__n_valid_days"], 2)
        self.assertTrue(pd.isna(s[SPEED]))

    def test_saved_daily_values_must_match_the_evidence(self):
        b = bouts_for_days([10, 10, 10])
        d = days_for_bouts(b)
        d.loc[0, SPEED] += .1
        with self.assertRaisesRegex(ValueError, "saved daily value does not match"):
            audit_for(b, d, [SPEED])

    def test_zero_walking_is_missing_quality_with_zero_support(self):
        b = bouts_for_days([10, 10, 10])
        d = days_for_bouts(b, 4)
        a = audit_for(b, d, [SPEED])
        self.assertEqual(a.iloc[-1].n_usable_bouts, 0)
        self.assertEqual(a.iloc[-1].reason, "missing_daily_estimate")

    def test_missing_and_invalid_support_evidence_is_rejected(self):
        b = bouts_for_days([10])
        d = days_for_bouts(b, 1)
        for bad, message in ((b.drop(columns="n_strides"), "Missing per-bout"),
                             (b.assign(day=2), "unknown day"),
                             (b.assign(n_strides=-1), "nonnegative integers")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                audit_for(bad, d, [SPEED])
        with self.assertRaisesRegex(ValueError, "unique, nonmissing"):
            audit_for(b, pd.concat([d, d]), [SPEED])
        # Repeated identical bouts leave a mean unchanged but can inflate its
        # support above a threshold; they must not count as new observations.
        with self.assertRaisesRegex(ValueError, "unique, nonmissing day/start/end"):
            audit_for(pd.concat([b, b], ignore_index=True), d, [SPEED])
        for kwargs in ({"min_bouts_mean": 0}, {"min_bouts_p90": 1}, {"min_bouts_cv": 2.5}, {"min_days": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GaitQualityRule(**kwargs)

    def test_final_masks_preserve_qc_and_historical_cohort_rows(self):
        metric = "gait_" + SPEED
        count = metric + "__n_valid_days"
        frame = pd.DataFrame({"group": ["BO", "BO", "RA"], "gait_n_valid_days": [3, 2, 3],
                              SUPPORT_RULE_COLUMN: [SUPPORT_RULE_VERSION, SUPPORT_RULE_VERSION, None],
                              metric: [.9, 1., 1.1], count: [2, 2, np.nan],
                              metric + "__n_bouts": [20, 20, np.nan], "gait_speed": [.5, .6, .7]})
        out = apply_minimum_observations(frame)
        self.assertTrue(out.loc[:1, metric].isna().all())
        self.assertEqual(out.loc[2, metric], 1.1)
        self.assertEqual(out.loc[1, metric + "__n_bouts"], 20)
        pd.testing.assert_series_equal(out.gait_speed, frame.gait_speed)
        pd.testing.assert_frame_equal(out, apply_minimum_observations(out))
        with self.assertRaisesRegex(ValueError, "Missing metric-specific"):
            apply_minimum_observations(frame.drop(columns=count))

    def test_export_uses_saved_evidence_and_fails_if_it_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "900001/T0/McRoberts/gait"
            folder.mkdir(parents=True)
            b = bouts_for_days([10, 10, 10])
            d = days_for_bouts(b).drop(columns=["valid_day", "valid_hours"])
            d.to_csv(folder / "900001_day_aggregation.csv", index=False)
            b.to_csv(folder / "900001_per_wb.csv", index=False)
            metadata = root / "metadata.csv"
            pd.DataFrame({"patient_id": [900001], "obs_pt_height": [170], "parkinsonf_b": [0],
                          "redcap_event_name": ["baseline_arm_1"]}).to_csv(metadata, index=False)
            path, summary = write_gait_exports(root, output_dir=root / "out", redcap_csv=metadata)
            self.assertTrue(path.is_file())
            self.assertTrue(np.isfinite(summary["gait_" + SPEED].iloc[0]))
            self.assertEqual(summary[SUPPORT_RULE_COLUMN].iloc[0], SUPPORT_RULE_VERSION)
            self.assertTrue((path.parent / "gait_T0_quality_qc.csv").is_file())
            (folder / "900001_per_wb.csv").unlink()
            with self.assertRaisesRegex(ValueError, "missing per-bout support"):
                write_gait_exports(root, output_dir=root / "other", redcap_csv=metadata)


if __name__ == "__main__":
    unittest.main()
