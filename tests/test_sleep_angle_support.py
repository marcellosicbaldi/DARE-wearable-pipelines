"""Missing calibrated axes remain unknown, with exact finite-data parity."""
import unittest

import numpy as np
import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal

from dare_wearables.wrist.sleep.angle_utils import build_anglez_5s_pl
from dare_wearables.wrist.sleep.time_support import include_invalid_acceleration, apply_sleep_time_support
from dare_wearables.wrist.sleep.vh2015_sib import vh2015_sib


class AngleSupportTests(unittest.TestCase):
    def frame(self, count=1200, start="2025-03-30 00:50Z"):
        return pl.DataFrame({"time": pd.date_range(start, periods=count, freq="100ms"),
                             "x_cal": np.sin(np.arange(count) / 29) * .1,
                             "y_cal": np.full(count, .3), "z_cal": np.full(count, .9)})

    def angle(self, frame):
        return build_anglez_5s_pl(frame, ts_col="time", x_col="x_cal", y_col="y_cal", z_col="z_cal")

    def test_exact_parity_with_established_finite_calculation_including_gaps_and_dst(self):
        for start in ["2025-03-30 00:59Z", "2025-10-26 00:59Z"]:
            df = self.frame(start=start).filter(~pl.int_range(pl.len()).is_between(100, 199))
            before = df.clone()
            ref = df.with_columns([
                pl.col(col).rolling_median_by("time", window_size="5s").alias(name)
                for col, name in [("x_cal", "a"), ("y_cal", "b"), ("z_cal", "c")]
            ]).with_columns((pl.col("c") / (pl.col("a")**2+pl.col("b")**2).sqrt())
                            .arctan().mul(180 / np.pi).alias("z_angle_5s"))
            ref = ref.group_by_dynamic("time", every="5s", closed="left", label="left").agg(pl.col("z_angle_5s").mean()).sort("time")
            assert_frame_equal(self.angle(df), ref, check_exact=True)
            assert_frame_equal(df, before, check_exact=True)

    def test_partial_bin_with_null_nan_or_infinity_is_unknown_without_signal_fill(self):
        for invalid in [None, float("nan"), float("inf")]:
            df = self.frame(150)
            values = df["z_cal"].to_list(); values[73] = invalid
            df = df.with_columns(pl.Series("z_cal", values, dtype=pl.Float64))
            before = df.clone()
            out = self.angle(df)
            self.assertEqual(out.height, 3)
            self.assertEqual(out["z_angle_5s"].null_count(), 1)
            self.assertIsNone(out["z_angle_5s"][1])
            self.assertTrue(np.isfinite(out["z_angle_5s"][0]))
            assert_frame_equal(df, before, check_exact=True)
            unknown = include_invalid_acceleration(pd.DataFrame(columns=["start", "end"]), df)
            self.assertEqual((unknown.end - unknown.start).sum(), pd.Timedelta(seconds=5))

    def test_all_null_axes_produce_unknown_angles(self):
        df = self.frame(100).with_columns(pl.lit(None, dtype=pl.Float64).alias("z_cal"))
        out = self.angle(df)
        self.assertEqual(out.height, 2)
        self.assertEqual(out["z_angle_5s"].null_count(), 2)

    def test_unknown_epoch_union_keeps_both_autumn_occurrences_and_raw_gap(self):
        df = self.frame(100, start="2025-10-26 00:00Z")
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("x_cal"))
        second = df.with_columns((pl.col("time") + pl.duration(hours=1)).cast(df.schema["time"]))
        df = pl.concat([df, second])
        raw = pd.DataFrame({"start": [pd.Timestamp("2025-10-26 00:00:05Z")],
                            "end": [pd.Timestamp("2025-10-26 00:00:15Z")]})
        out = include_invalid_acceleration(raw, df)
        self.assertEqual(len(out), 2)
        self.assertEqual((out.end-out.start).sum(), pd.Timedelta(seconds=25))
        labels = pd.DatetimeIndex(out.start).tz_convert("Europe/Rome")
        self.assertEqual(labels[0].hour, labels[1].hour)
        self.assertNotEqual(labels[0].utcoffset(), labels[1].utcoffset())
        finite = self.frame()
        self.assertIs(include_invalid_acceleration(raw, finite), raw)

    def test_unknown_bin_splits_sleep_bouts_and_is_removed_from_wake_metrics(self):
        df = self.frame(9000).with_columns(pl.lit(0.).alias("x_cal"))
        df = df.with_columns(pl.when(pl.int_range(pl.len()).is_between(4500, 4510))
                             .then(None).otherwise(pl.col("z_cal")).alias("z_cal"))
        result = vh2015_sib(df, ts_col="time", x_col="x_cal", y_col="y_cal", z_col="z_cal", min_bout_minutes=1)
        bouts = result["sib_bouts"].to_pandas()
        missing = include_invalid_acceleration(pd.DataFrame(columns=["start", "end"]), df)
        a, b = missing.iloc[0][["start", "end"]]
        self.assertTrue(((bouts.end <= a) | (bouts.start >= b)).all())
        left, right = pd.Timestamp("2025-03-30 00:00Z"), pd.Timestamp("2025-03-30 08:00Z")
        table = pd.DataFrame({"night_id": [1], "spt_start": [left], "spt_end": [right],
                              "TST": [pd.Timedelta(hours=8)], "WASO": [pd.Timedelta(0)]})
        sleep = pd.DataFrame({"night_id": [1], "start": [left], "end": [right]})
        metrics = apply_sleep_time_support(table, missing, sleep_bouts=sleep).iloc[0]
        self.assertEqual(metrics.unknown_time_seconds, 5)
        self.assertEqual(metrics.observed_tst, pd.Timedelta(hours=8, seconds=-5))
        self.assertEqual(metrics.TST, pd.Timedelta(hours=8))
        self.assertEqual(metrics.assumed_sleep_seconds, 5)
        self.assertEqual(metrics.WASO, pd.Timedelta(0))
        self.assertTrue(metrics.sleep_gap_metrics_available)


if __name__ == "__main__":
    unittest.main()
