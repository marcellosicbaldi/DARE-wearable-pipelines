"""UTC survives real Polars/Parquet boundaries; coverage never depends on recovery."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import polars as pl

from dare_wearables.lower_back.nonwear.ggir2023 import NonwearOptions, detect_nonwear
from dare_wearables.lower_back.posture.lying_functions import qc_tib_night_wear, tib_observation_coverage
from scripts.reexport_lower_back_time_metadata import observation_grid, restore_window_times
from scripts.compare_wrist_lower_back_dst import lag_diagnostic, summaries, windows_for


class TimestampExportTests(unittest.TestCase):
    def test_detector_utc_parquet_round_trip_and_dst_folds(self):
        options = NonwearOptions(window_seconds=1800., step_seconds=60.)
        for start in ('2025-03-30T00:20:00Z', '2025-10-26T00:20:00Z'):
            for input_zone in ('UTC', 'Europe/Rome'):
                with self.subTest(start=start, input_zone=input_zone), tempfile.TemporaryDirectory() as directory:
                    times = pd.date_range(start, periods=4200, freq='s').tz_convert(input_zone)
                    acc = pl.from_pandas(pd.DataFrame({'ts':times, 'x':0., 'y':0., 'z':1.}))
                    result = detect_nonwear(acc, freq=1., options=options)
                    windows = result.window_df.to_pandas()
                    path = Path(directory)/'windows.parquet'
                    windows.to_parquet(path, index=False)
                    saved = pd.read_parquet(path)
                    self.assertEqual(str(saved.win_start.dt.tz), 'UTC')
                    self.assertEqual(str(saved.win_end.dt.tz), 'UTC')
                    np.testing.assert_array_equal(saved.win_start.array.asi8, times[::60].asi8)
                    np.testing.assert_array_equal(saved.win_end.array.asi8, times[59::60].asi8)
                    self.assertEqual(result.nonwear_df.schema['start'].time_zone, 'UTC')
                    local = saved.win_start.dt.tz_convert('Europe/Rome')
                    if start.startswith('2025-03'):
                        self.assertFalse(local.dt.hour.eq(2).any())
                    else:
                        repeated = saved.loc[local.dt.strftime('%H:%M').eq('02:25'), 'win_start']
                        self.assertEqual(len(repeated), 2)
                        self.assertEqual(repeated.iloc[1]-repeated.iloc[0], pd.Timedelta(hours=1))

    def test_segmented_and_empty_detector_outputs_keep_timezone_and_decisions(self):
        options = NonwearOptions(window_seconds=1800., step_seconds=60.)
        times = pd.date_range('2025-10-26T00:00Z', periods=180, freq='s')
        times = times[:90].append(times[90:]+pd.Timedelta(seconds=30))
        aware = pl.from_pandas(pd.DataFrame({'ts':times, 'x':0., 'y':0., 'z':1.}))
        naive = aware.with_columns(pl.col('ts').dt.replace_time_zone(None))
        a = detect_nonwear(aware, freq=1., options=options, segment_bounds=[[0,90],[90,180]])
        b = detect_nonwear(naive, freq=1., options=options, segment_bounds=[[0,90],[90,180]])
        for name in ('window_df','nonwear_df'):
            left, right = getattr(a,name).to_pandas(), getattr(b,name).to_pandas()
            for col in left:
                if isinstance(left[col].dtype, pd.DatetimeTZDtype):
                    self.assertEqual(str(left[col].dt.tz), 'UTC')
                    left[col] = left[col].dt.tz_localize(None)
            pd.testing.assert_frame_equal(left, right, check_exact=True)
        empty = detect_nonwear(aware.head(0), freq=1., options=options)
        self.assertEqual(empty.window_df.schema['win_start'].time_zone, 'UTC')
        self.assertEqual(empty.nonwear_df.schema['end'].time_zone, 'UTC')

    def anchored_windows(self):
        starts = pd.to_datetime(['2025-10-26T00:25Z', '2025-10-26T01:25Z'])
        windows = pd.DataFrame({'segment':[0,1], 'start_sample':[0,60], 'stop_sample':[60,120],
            'win_start':starts.tz_localize(None),
            'win_end':(starts+pd.Timedelta(seconds=59)).tz_localize(None), 'is_final_nonwear':[True,False]})
        anchors = pd.DataFrame({'segment':[0,1], 'start_sample':[0,60], 'stop_sample':[60,120],
            'start':starts, 'end':starts+pd.Timedelta(seconds=60)})
        return windows, anchors

    def test_metadata_derivative_uses_exact_utc_sample_anchors(self):
        windows, anchors = self.anchored_windows()
        fixed = restore_window_times(windows, anchors, 1.)
        self.assertEqual(str(fixed.win_start.dt.tz), 'UTC')
        self.assertEqual(fixed.win_start.dt.tz_convert('Europe/Rome').dt.hour.tolist(), [2,2])
        np.testing.assert_array_equal(fixed.win_start.array.asi8, windows.win_start.array.asi8)
        pd.testing.assert_frame_equal(fixed.drop(columns=['win_start','win_end']), windows.drop(columns=['win_start','win_end']))
        self.assertIsNone(windows.win_start.dt.tz)

    def test_metadata_derivative_rejects_missing_naive_duplicate_and_shifted_anchors(self):
        windows, anchors = self.anchored_windows()
        naive = anchors.copy()
        naive['start'] = naive.start.dt.tz_localize(None)
        shifted = anchors.copy()
        shifted['start'] += pd.Timedelta(hours=1)
        for invalid in (anchors.iloc[:1], naive, pd.concat([anchors,anchors]), shifted):
            with self.subTest(invalid=str(invalid)), self.assertRaises(ValueError):
                restore_window_times(windows, invalid, 1.)

    def test_tib_coverage_is_unconditional_and_preserves_existing_qc(self):
        for day in ('2025-03-29','2025-10-25'):
            start = pd.Timestamp(day+' 18:00', tz='Europe/Rome').tz_convert('UTC')
            end = (pd.Timestamp(day)+pd.Timedelta(days=1, hours=11)).tz_localize('Europe/Rome').tz_convert('UTC')
            index = pd.date_range(start, end, freq='s', inclusive='left')
            wear = pd.Series(True, index=index)
            tib = pd.DataFrame({'day_start':[start-pd.Timedelta(hours=6)], 'day_end':[end+pd.Timedelta(hours=1)],
                'tib_start':[start], 'tib_end':[end]})
            implicit, _ = qc_tib_night_wear(tib, wear)
            explicit, _ = qc_tib_night_wear(tib, wear, observed_1hz=wear)
            pd.testing.assert_frame_equal(implicit, explicit)
            self.assertEqual(implicit.time_invalid_hours_night.iloc[0], 0.)
            self.assertEqual(implicit.observed_frac_in_tib.iloc[0], 1.)
            self.assertEqual(implicit.observed_hours_night.iloc[0], len(index)/3600)
        empty, valid = qc_tib_night_wear(tib.iloc[:0], wear)
        for table in (empty,valid):
            for col in ('observed_hours_night','time_invalid_hours_night','observed_frac_in_tib'):
                self.assertEqual(table[col].dtype, float)

    def test_saved_grid_must_establish_observation_support(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'time_quality').mkdir()
            pd.DataFrame({'start':['2025-01-01T00:00Z'], 'end':['2025-01-01T00:01Z']}).to_csv(root/'time_quality/time_invalid_intervals.csv',index=False)
            with self.assertRaisesRegex(ValueError,'discontinuous'):
                observation_grid(root, {'analysis':{'segment_count':1}}, {})
            (root/'nonwear').mkdir()
            pd.DataFrame({'datetime':['2025-01-01 00:00:00'], 'time_valid':[True]}).to_csv(root/'nonwear/wear_time_quality_1hz.csv',index=False)
            with self.assertRaisesRegex(ValueError,'naive'):
                observation_grid(root, {}, {})

    def test_comparison_windows_preserve_elapsed_dst_hours_and_earlier_day(self):
        for date,hours in (('2025-03-30',5),('2025-10-26',7)):
            windows=windows_for(date,2)
            start,end=windows['night']
            self.assertEqual((end-start).total_seconds()/3600,hours)
            self.assertEqual(windows['before'][0].tz_convert('Europe/Rome').date(),
                             (pd.Timestamp(date)-pd.Timedelta(days=2)).date())
        with self.assertRaises(ValueError):
            windows_for('2025-03-30',0)

    def test_movement_diagnostic_compares_identical_support_and_no_filled_measurements(self):
        start=pd.Timestamp('2025-03-30T06:00Z')
        index=pd.date_range(start,periods=2160,freq='10s')
        movement=pd.DataFrame({'std':np.random.default_rng(42).uniform(size=len(index))},index=index)
        scores=lag_diagnostic(movement,movement)
        self.assertEqual({r['common_10s_bins'] for r in scores},{1440})
        self.assertEqual(scores[1]['spearman_rho'],1.)
        self.assertTrue(all(abs(r['spearman_rho'])<.1 for r in (scores[0],scores[2])))
        # Leading/trailing absent support must remain visible, not disappear
        # when resampling only the available interior part of a recording.
        native=pd.Series(1.,index=pd.date_range(start+pd.Timedelta(seconds=10),periods=10,freq='s'))
        one,ten,info=summaries(native,start,start+pd.Timedelta(seconds=30))
        self.assertEqual(info['empty_seconds'],20)
        self.assertTrue(one.loc[one['count'].eq(0),'min'].isna().all())
        self.assertTrue(ten.loc[~ten.adequate_support,'std'].isna().all())


if __name__ == '__main__':
    unittest.main()
