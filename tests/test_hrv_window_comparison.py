"""Same-boundary comparisons must not substitute adjacent windows or bridge gaps."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1]/"scripts/compare_hrv_subject_windows.py"
spec = importlib.util.spec_from_file_location("hrv_comparison", SCRIPT)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class ComparisonTests(unittest.TestCase):
    def test_saved_midpoints_are_parsed_before_generating_the_plot(self):
        start = pd.Timestamp("2024-01-01", tz="Europe/Rome")
        frame = pd.DataFrame([dict(participant="900001", paired=True, retained=True,
            window_start=str(start), window_end=str(start+pd.Timedelta(minutes=5)),
            time=str(start+pd.Timedelta(seconds=150)), spt_start=start,
            old_rmssd=30., new_rmssd=30.1, old_mean_hr=60., new_mean_hr=60.01)])
        parsed = comparison.parse_windows(frame, "Europe/Rome")
        with tempfile.TemporaryDirectory() as tmp:
            comparison.plot_comparison(parsed, Path(tmp))
            self.assertGreater((Path(tmp)/"window_comparison.png").stat().st_size, 1000)

    def test_shifted_windows_use_the_same_boundaries_without_nearest_matching(self):
        start = pd.Timestamp("2024-01-01", tz="Europe/Rome")
        index = pd.date_range(start, periods=700, freq="s")
        ibi = pd.Series(np.tile([.8, 1., 1.2, 1.], 175), index=index)
        old = pd.DataFrame({"window_start": [start], "window_end": [start+pd.Timedelta(seconds=360)]})
        left, right = start+pd.Timedelta(seconds=60), start+pd.Timedelta(seconds=360)
        values = comparison.paper.interval_metrics(ibi.loc[left:right].to_numpy())
        candidates = pd.DataFrame([dict(window_start=left, window_end=right, metrics_valid=True,
                                        retained=True, **values)])
        result = comparison.compare_same_windows(candidates, old, ibi).iloc[0]
        self.assertTrue(result.paired)
        self.assertFalse(result.old_native_exact_match)
        for metric in comparison.METRICS:
            self.assertEqual(result[f"delta_{metric}"], 0.)

    def test_gap_in_legacy_window_support_cannot_be_bridged(self):
        start = pd.Timestamp("2024-01-01", tz="UTC")
        old = pd.DataFrame({"window_start": [start, start+pd.Timedelta(seconds=400)],
                            "window_end": [start+pd.Timedelta(seconds=300), start+pd.Timedelta(seconds=700)]})
        ibi = pd.Series(1., index=pd.date_range(start, periods=701, freq="s"))
        candidate = pd.DataFrame([dict(window_start=start+pd.Timedelta(seconds=200),
                                      window_end=start+pd.Timedelta(seconds=500), metrics_valid=True,
                                      retained=True, rmssd=0., mean_hr=60., sdnn=0., PIP=.9)])
        result = comparison.compare_same_windows(candidate, old, ibi).iloc[0]
        self.assertFalse(result.old_support_complete)
        self.assertFalse(result.paired)
        self.assertTrue(np.isnan(result.old_rmssd))

    def test_archived_series_schema_and_native_range_read(self):
        start = pd.Timestamp("2024-01-01", tz="Europe/Rome")
        index = pd.date_range(start, periods=1000, freq="s")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # An unrelated ambiguous autumn timestamp must not affect this night.
            history = pd.Series(1., index=index.tz_localize(None))
            history.loc[pd.Timestamp("2024-10-27 02:05:00")] = 1.
            history.to_frame().to_parquet(root/"ibi.parquet")
            local = comparison.legacy_ibi(root/"ibi.parquet", start, start+pd.Timedelta(seconds=300), "Europe/Rome")
            self.assertEqual(len(local), 301)
            pd.DataFrame({"ppg": np.arange(len(index))}, index=index.tz_localize(None)).to_parquet(root/"ppg.parquet")
            raw = comparison.read_signal_range(root/"ppg.parquet", start+pd.Timedelta(seconds=10),
                                                start+pd.Timedelta(seconds=20), "Europe/Rome",
                                                allow_legacy_clock=True)
            self.assertEqual(raw.ppg.tolist(), list(range(10, 20)))
            self.assertEqual(str(raw.index.tz), "UTC")
            self.assertIn("unverified", raw.attrs["time_basis"])


if __name__ == "__main__":
    unittest.main()
