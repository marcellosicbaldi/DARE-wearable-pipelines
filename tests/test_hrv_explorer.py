"""Saved HRV exploration preserves native time, units and selection boundaries."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from dare_wearables.visualization.hrv import HRVExplorer, display_samples, mask_spans, minute_rmssd, plot_hrv_night


class HRVExplorerTests(unittest.TestCase):
    def test_artifact_spans_retain_brief_episodes_and_do_not_cross_gaps(self):
        index = pd.to_datetime([0, 15_625_000, 31_250_000, 2_000_000_000], unit="ns", utc=True)
        spans = mask_spans(index, [True, False, True, True])
        self.assertEqual(len(spans), 3)
        self.assertEqual((spans[0][1]-spans[0][0]).total_seconds(), 1/64)
        self.assertEqual(spans[1][1], index[2]+pd.Timedelta(seconds=1/64))
        self.assertEqual(spans[2][0], index[3])

    def test_diagnostic_minute_rmssd_requires_one_covered_support(self):
        start = pd.Timestamp("2024-01-01", tz="UTC")
        index = pd.date_range(start, periods=61, freq="s")
        ibi = pd.DataFrame({"ibi_ms": np.resize([1000., 1100.], 61), "segment": 0}, index=index)
        end = start+pd.Timedelta(minutes=1)
        result = minute_rmssd(ibi, start, end, [(start, end)], accepted_supports=[])
        self.assertEqual(result.rmssd.iloc[0], 100.)
        self.assertFalse(result.retained.iloc[0])
        ibi.loc[index[30]:, "segment"] = 1
        result = minute_rmssd(ibi, start, end, [(start, end)])
        self.assertTrue(pd.isna(result.rmssd.iloc[0]))
        ibi["segment"] = 0
        result = minute_rmssd(ibi, start, end, [(start, index[20]), (index[40], end)])
        self.assertTrue(pd.isna(result.rmssd.iloc[0]))

    def test_overview_keeps_native_extrema_and_explicit_gaps(self):
        x = np.arange(100, dtype=float)/64/86400
        x[50:] += 10/86400
        y = np.sin(np.arange(100))
        y[25], y[75] = -100., 200.
        xp, yp, thinned = display_samples(x, y, x[0], x[-1], max_points=10)
        self.assertTrue(thinned)
        self.assertIn(-100., yp)
        self.assertIn(200., yp)
        self.assertTrue(np.isnan(xp).any())
        self.assertTrue(set(yp[np.isfinite(yp)]).issubset(set(y)))
        fullx, fully, thinned = display_samples(x, y, x[10], x[20], max_points=20)
        self.assertFalse(thinned)
        np.testing.assert_array_equal(fullx, x[10:21])
        np.testing.assert_array_equal(fully, y[10:21])
        # A nonfinite source sample must also break an overview line even when
        # that sample is omitted by visual thinning.
        x = np.arange(100, dtype=float)/64/86400
        y[49] = np.nan
        xp, yp, _ = display_samples(x, y, x[0], x[-1], max_points=10)
        self.assertTrue(np.isnan(xp).any())
        self.assertTrue(np.isnan(yp).any())

    def test_loader_resolves_recovered_checkpoint_and_native_ibi_schemas(self):
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = pd.Timestamp("2024-01-01 22:00", tz="Europe/Rome")
            end = start+pd.Timedelta(minutes=7)
            sensor = root/"input/900001/T0/Empatica"
            old_dir = sensor/"hrv"
            new_dir = root/"recovery/unrelated_path/hrv"
            final = root/"final"
            for path in (old_dir, new_dir, final, new_dir.parent/"nocturnal_bursts"):
                path.mkdir(parents=True, exist_ok=True)
            raw_index = pd.date_range(start-pd.Timedelta(seconds=10), periods=440*64, freq=pd.Timedelta(seconds=1/64))
            pd.DataFrame({"ppg": np.sin(np.arange(len(raw_index))/8)}, index=raw_index.tz_localize(None)).to_parquet(sensor/"ppg.parquet")
            beat_index = pd.date_range(start, end, freq="s")
            pd.Series(1., index=beat_index.tz_localize(None), name=0).to_frame().to_parquet(old_dir/"ibi_quiet.parquet")
            pd.DataFrame({"ibi": 1.1, "quiet_segment_id": 0, "interpolated": False}, index=beat_index).to_parquet(new_dir/"ibi_quiet.parquet")
            windows = pd.DataFrame({"day": [5, 6], "window_start": [start.tz_localize(None), start.tz_localize(None)],
                "window_end": [(start+pd.Timedelta(minutes=5)).tz_localize(None)]*2,
                "time": [(start+pd.Timedelta(minutes=2.5)).tz_localize(None)]*2,
                "window_length_s": 300., "rmssd": [20., 30.]})
            windows.to_csv(old_dir/"hrv_night.csv", index=False)
            new = windows.iloc[[0]].copy()
            new["day"], new["retained"], new["quality_pass"], new["metrics_valid"] = 1, True, True, True
            new.to_csv(new_dir/"hrv_windows_all.csv", index=False)
            quality = pd.DataFrame({"artifact_score": 0.}, index=raw_index)
            quality.iloc[640:642, 0] = .5
            quality.to_parquet(new_dir/"sqa_samples.parquet")
            pd.DataFrame({"start": [start+pd.Timedelta(seconds=20)], "end": [start+pd.Timedelta(seconds=22)]}).to_csv(new_dir.parent/"nocturnal_bursts/bursts_used.csv", index=False)
            pd.DataFrame({"start": [start], "end": [end]}).to_csv(new_dir/"quiet_periods.csv", index=False)
            manifest = {"complete": True, "inventory": {"visit": "T0", "subjects": [{"participant": "900001",
                "sources": {"ppg": {"path": str(sensor/"ppg.parquet")}, "legacy_windows": {"path": str(old_dir/"hrv_night.csv")}},
                "nights": [{"day": 2, "legacy_day": 5, "night": {"spt_start": str(start), "spt_end": str(end)}}]}]}}
            (final/"run_manifest.json").write_text(json.dumps(manifest))
            (final/"night_sources.json").write_text(json.dumps({"900001": [{"day": 2, "output_dir": str(new_dir), "status": "completed", "recovered": True}]}))
            explorer = HRVExplorer(root)
            data = explorer.load("0900001", 2)
            self.assertEqual(len(data.old_windows), 1)
            self.assertEqual(data.old_windows.day.iloc[0], 5)
            self.assertEqual(data.new_windows.day.iloc[0], 1)
            self.assertEqual(data.old_ibi.ibi_ms.iloc[0], 1000.)
            self.assertEqual(data.new_ibi.ibi_ms.iloc[0], 1100.)
            self.assertEqual(data.raw.index[0], start)
            self.assertLessEqual(data.raw.index[-1], end)
            self.assertEqual(len(data.artifacts), 1)
            viewer = plot_hrv_night(data, view_minutes=2)
            self.assertEqual(len(viewer.axes), 3)
            left = viewer._origin+1/1440
            viewer.axes[2].set_xlim(left, left+1/1440)
            self.assertGreaterEqual(np.nanmin(viewer.raw_line.get_xdata()), left)
            self.assertTrue(viewer.axes[0].get_shared_x_axes().joined(viewer.axes[0], viewer.axes[2]))
            viewer._key(SimpleNamespace(key="shift+right"))
            self.assertAlmostEqual((viewer.axes[0].get_xlim()[0]-viewer._origin)*1440, 2., places=5)
            viewer._key(SimpleNamespace(key="shift+home"))
            self.assertAlmostEqual(viewer.axes[0].get_xlim()[0], viewer._origin)
            viewer.fig.savefig(root/"preview.png")
            plt.close(viewer.fig)


if __name__ == "__main__":
    unittest.main()
