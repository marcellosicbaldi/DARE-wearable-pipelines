"""Synthetic SleepNet adapter tests. No weights, model or participant data run."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl

from dare_wearables.wrist.sleep.sleepnet import (
    sleep_bouts, prepare_sleepnet_input, run_sleepnet, compute_sleepnet_from_guider,
    select_inference_windows,
)
from dare_wearables.wrist.sleep.classifier import SleepNetOptions


def epochs(labels, start="2024-01-01 22:00"):
    times = pd.date_range(start, periods=len(labels), freq="30s", tz="Europe/Rome")
    return pd.DataFrame(dict(start=times, end=times + pd.Timedelta(seconds=30),
                             raw_label=pd.array(labels, dtype="Int16")))


def prepared(seconds=60, start="2024-01-01 22:00", hz=32):
    times = pd.date_range(start, periods=seconds * hz, freq=pd.Timedelta(seconds=1 / hz), tz="Europe/Rome")
    return pl.DataFrame(dict(time=times, x_cal=np.zeros(len(times)), y_cal=np.ones(len(times)), z_cal=np.zeros(len(times))))


def fixture_times(*args, **kwargs):
    value = pd.to_datetime(*args, **kwargs)
    if isinstance(value, pd.DatetimeIndex) and value.tz is None:
        return value.tz_localize("Europe/Rome")
    return value


EMPTY_NW = pd.DataFrame(columns=["start", "end"])


class BoundaryTests(unittest.TestCase):
    def calculate(self, data, guider=None, **kwargs):
        bouts = sleep_bouts(data)
        anchors = bouts.loc[bouts.duration >= pd.Timedelta(minutes=5)]
        if guider is None:
            guider = pd.DataFrame(dict(night_id=[1], start=[data.start.min()], end=[data.end.max()]))
        return compute_sleepnet_from_guider(guider, anchors, data, EMPTY_NW, **kwargs)

    def test_short_interior_sleep_counts_but_short_edge_sleep_does_not(self):
        # 2 min brief sleep; 1 min wake; 5 min anchor; 1 min wake;
        # 2 min brief sleep; 1 min wake; 5 min anchor; 1 min wake; 2 min sleep.
        data = epochs([1]*4 + [0]*2 + [1]*10 + [0]*2 + [2]*4 + [0]*2 + [4]*10 + [0]*2 + [1]*4)
        out, anchors, raw = self.calculate(data)
        row = out.iloc[0]
        self.assertEqual(len(anchors), 2)
        self.assertEqual(len(raw), 3)
        self.assertEqual(row.spt_start, data.start.iloc[6])
        self.assertEqual(row.spt_end, data.end.iloc[33])
        self.assertEqual(row.TST, pd.Timedelta(minutes=12))
        self.assertEqual(row.WASO, pd.Timedelta(minutes=2))
        self.assertEqual(row.n_awakenings, 2)
        self.assertAlmostEqual(row.sleep_efficiency, 12/14)
        self.assertTrue(row.sleep_metrics_complete)

    def test_exact_five_minutes_qualifies_nine_epochs_do_not(self):
        for count, found in [(9, False), (10, True)]:
            with self.subTest(count=count):
                out, assigned, raw = self.calculate(epochs([1]*count))
                self.assertEqual(bool(out.iloc[0].spt_found), found)
                if found:
                    self.assertEqual(out.iloc[0].spt_dur, pd.Timedelta(minutes=5))

    def test_unknown_breaks_boundary_bout_and_is_never_wake(self):
        out, _, _ = self.calculate(epochs([1]*10 + [pd.NA]*2 + [1]*10))
        row = out.iloc[0]
        self.assertFalse(row.sleep_metrics_complete)
        self.assertTrue(row.sleep_metrics_available)
        self.assertEqual(row.TST, pd.Timedelta(minutes=10))
        self.assertEqual(row.WASO, pd.Timedelta(0))
        self.assertEqual(row.n_awakenings, 0)
        self.assertAlmostEqual(row.sleep_efficiency, 10/11)
        self.assertEqual(row.sleep_efficiency_scored, 1)
        self.assertEqual(row.observed_tst, pd.Timedelta(minutes=10))
        self.assertEqual(row.observed_wake, pd.Timedelta(0))
        self.assertEqual(row.unscored_dur_in_spt, pd.Timedelta(minutes=1))
        out, _, _ = self.calculate(epochs([1]*5 + [pd.NA] + [1]*5))
        self.assertFalse(out.iloc[0].spt_found)

    def test_missing_time_does_not_inflate_wake_duration_or_awakening_counts(self):
        data = epochs([1]*10 + [0]*2 + [pd.NA]*2 + [0]*2 + [1]*10)
        out, _, _ = self.calculate(data)
        row = out.iloc[0]
        self.assertEqual(row.TST, pd.Timedelta(minutes=10))
        self.assertEqual(row.WASO, pd.Timedelta(minutes=2))
        self.assertEqual(row.unscored_dur_in_spt, pd.Timedelta(minutes=1))
        self.assertEqual(row.max_wake_gap, pd.Timedelta(minutes=1))
        self.assertEqual(row.n_awakenings, 1)
        self.assertEqual(row.sleep_metrics_status, 'computed_from_scored_epochs')

    def test_existing_overlap_and_contained_boundary_assignment(self):
        data = epochs([1]*10 + [0]*2 + [1]*10)
        guider = pd.DataFrame(dict(night_id=[7], start=[data.start.iloc[2]], end=[data.end.iloc[-1]]))
        overlap, _, _ = self.calculate(data, guider)
        contained, _, _ = self.calculate(data, guider, sib_assignment_mode="contained")
        self.assertEqual(overlap.iloc[0].spt_start, data.start.iloc[0])
        self.assertEqual(contained.iloc[0].spt_start, data.start.iloc[12])

    def test_adjacent_independent_spt_windows_do_not_form_a_shared_boundary_bout(self):
        data = epochs([1]*12)
        data['inference_window_id'] = [1]*6 + [2]*6
        bouts = sleep_bouts(data)
        self.assertEqual(bouts.duration.tolist(), [pd.Timedelta(minutes=3)]*2)
        self.assertTrue(bouts.loc[bouts.duration >= pd.Timedelta(minutes=5)].empty)


class InputTests(unittest.TestCase):
    def test_32_hz_regularization_has_complete_900_sample_epochs(self):
        table, x, pid = prepare_sleepnet_input(prepared(), EMPTY_NW)
        self.assertEqual(x.shape, (2, 3, 900))
        np.testing.assert_array_equal(x[:, 1], 1)
        self.assertEqual(table.status.tolist(), ["ready", "ready"])
        self.assertEqual(pid.tolist(), [1, 1])

    def test_gap_and_nonwear_are_not_interpolated(self):
        data = prepared(120).to_pandas()
        # A missing second invalidates the second epoch, rather than compressing time.
        data = data.loc[~((data.time >= pd.Timestamp("2024-01-01 22:00:40", tz="Europe/Rome")) & (data.time < pd.Timestamp("2024-01-01 22:00:41", tz="Europe/Rome")))]
        nw = pd.DataFrame(dict(start=[pd.Timestamp("2024-01-01 22:01:20", tz="Europe/Rome")], end=[pd.Timestamp("2024-01-01 22:01:21", tz="Europe/Rome")]))
        table, x, pid = prepare_sleepnet_input(pl.from_pandas(data), nw)
        self.assertEqual(table.status.tolist(), ["ready", "missing_data", "nonwear", "ready"])
        self.assertEqual(len(x), 2)
        self.assertEqual(len(set(pid)), 2)

    def test_noon_does_not_split_continuous_spt_input(self):
        table, x, pid = prepare_sleepnet_input(prepared(120, start="2024-01-01 11:59"), EMPTY_NW)
        self.assertEqual(len(x), 4)
        self.assertEqual(pid.tolist(), [1, 1, 1, 1])

    def test_injected_runtime_preserves_every_raw_label(self):
        class Fake:
            report = {"synthetic": True}
            def infer(self, x, pid):
                labels = np.array([1]*10 + [0]*2 + [2]*4)
                return labels, np.eye(5)[labels]
        windows = pd.DataFrame(dict(spt_start=[pd.Timestamp('2024-01-01 22:00', tz="Europe/Rome")],
                                    spt_end=[pd.Timestamp('2024-01-01 22:08', tz="Europe/Rome")]))
        result = run_sleepnet(prepared(480), EMPTY_NW, inference_windows=windows, session=Fake())
        self.assertEqual(result["epochs"].raw_label.tolist(), [1]*10 + [0]*2 + [2]*4)
        self.assertEqual(len(result["boundary_bouts"]), 1)
        self.assertEqual(len(result["raw_sleep_bouts"]), 2)
        self.assertEqual(str(result["epochs"].start.dt.tz), "UTC")

    def test_spt_edges_keep_only_complete_epochs_and_outside_is_not_wake(self):
        windows = pd.DataFrame(dict(spt_start=[pd.Timestamp('2024-01-01 22:00:15', tz="Europe/Rome")],
                                    spt_end=[pd.Timestamp('2024-01-01 22:02:45', tz="Europe/Rome")]))
        class Fake:
            report = {}
            def infer(self, x, pid):
                self.count = len(x)
                return np.ones(len(x), dtype=int), np.tile([0, 1, 0, 0, 0], (len(x), 1))
        runtime = Fake()
        result = run_sleepnet(prepared(240), EMPTY_NW, inference_windows=windows, session=runtime)
        scored = result['epochs'].loc[result['epochs'].status.eq('scored')]
        self.assertEqual(runtime.count, 4)
        self.assertEqual(scored.start.min(), pd.Timestamp('2024-01-01 22:00:30', tz="Europe/Rome"))
        self.assertEqual(scored.end.max(), pd.Timestamp('2024-01-01 22:02:30', tz="Europe/Rome"))
        outside = result['epochs'].loc[result['epochs'].status.eq('outside_inference')]
        self.assertEqual(len(outside), 4)
        self.assertTrue(outside.raw_label.isna().all())

    def test_spt_boundaries_and_missing_data_restart_sequences(self):
        data = prepared(240).to_pandas()
        data = data.loc[~data.time.between('2024-01-01 22:01:10', '2024-01-01 22:01:11')]
        windows = pd.DataFrame(dict(spt_start=fixture_times(['2024-01-01 22:00', '2024-01-01 22:02']),
                                    spt_end=fixture_times(['2024-01-01 22:02', '2024-01-01 22:04'])))
        table, x, pid, _ = select_inference_windows(
            prepare_sleepnet_input(pl.from_pandas(data), EMPTY_NW), windows)
        self.assertEqual(len(x), 7)
        self.assertEqual(pid.tolist(), [1, 1, 2, 3, 3, 3, 3])
        self.assertEqual(table.status.eq('missing_data').sum(), 1)

    def test_no_vh2015_spt_means_no_inference_or_fallback(self):
        class Fake:
            def infer(self, *args):
                raise AssertionError('No model inference without VH2015 SPT')
        result = run_sleepnet(prepared(), EMPTY_NW,
                              inference_windows=pd.DataFrame(columns=['spt_start', 'spt_end']), session=Fake())
        self.assertTrue(result['epochs'].status.eq('outside_inference').all())
        self.assertTrue(result['epochs'].raw_label.isna().all())
        self.assertTrue(result['boundary_bouts'].empty)

    def test_overlapping_spt_contexts_are_rejected(self):
        windows = pd.DataFrame(dict(spt_start=fixture_times(['2024-01-01 22:00', '2024-01-01 22:00:30'], format='mixed'),
                                    spt_end=fixture_times(['2024-01-01 22:01', '2024-01-01 22:02'])))
        with self.assertRaisesRegex(ValueError, 'must not overlap'):
            select_inference_windows(prepare_sleepnet_input(prepared(120), EMPTY_NW), windows)

    def test_invalid_algorithm_and_config_are_rejected(self):
        from dare_wearables.wrist.sleep.classifier import validate_algorithm
        for algorithm in ("", "other", None):
            with self.assertRaises(ValueError):
                validate_algorithm(algorithm)
        with self.assertRaises(ValueError):
            SleepNetOptions(boundary_min_minutes=0)
        with self.assertRaises(ValueError):
            SleepNetOptions(source_repo=Path("relative"))


class IntegrationTests(unittest.TestCase):
    def test_diary_fallback_handles_missing_nights_and_absent_hdcza_spt(self):
        from dare_wearables.wrist.sleep.pipeline import select_hdcza_fallback
        diary = pd.DataFrame(dict(
            guider_start=fixture_times(['2024-01-02 00:30', '2024-01-03 23:00']),
            guider_end=fixture_times(['2024-01-02 08:00', '2024-01-04 07:00'])))
        hdcza = pd.DataFrame(dict(
            night_id=[1, 2, 3, 4], window_date=pd.date_range('2024-01-01', periods=4).date,
            spt_start=fixture_times(['2024-01-01 21:00', '2024-01-02 23:00', None, '2024-01-04 23:00']),
            spt_end=fixture_times(['2024-01-01 22:00', '2024-01-03 07:00', None, '2024-01-05 07:00'])))
        # A diary still takes priority when the HDCZA interval doesn't overlap,
        # or when HDCZA failed to find an SPT on that same night.
        self.assertEqual(select_hdcza_fallback(diary, hdcza).night_id.tolist(), [2, 4])
        self.assertEqual(select_hdcza_fallback(diary.iloc[:0], hdcza).night_id.tolist(), [1, 2, 3, 4])
        self.assertTrue(select_hdcza_fallback(diary, hdcza.iloc[:0]).empty)
        invalid = pd.DataFrame(dict(guider_start=[pd.NaT], guider_end=[pd.NaT]))
        self.assertEqual(len(select_hdcza_fallback(invalid, hdcza)), 4)

    def test_diary_fallback_uses_local_night_dates_across_dst(self):
        from dare_wearables.wrist.sleep.pipeline import select_hdcza_fallback
        diary = pd.DataFrame(dict(
            guider_start=[pd.Timestamp('2024-03-31 00:30', tz='Europe/Rome')],
            guider_end=[pd.Timestamp('2024-03-31 08:00', tz='Europe/Rome')]))
        hdcza = pd.DataFrame(dict(
            spt_start=[pd.Timestamp('2024-03-30 23:00', tz='Europe/Rome'),
                       pd.Timestamp('2024-03-31 23:00', tz='Europe/Rome')],
            spt_end=[pd.Timestamp('2024-03-31 07:00', tz='Europe/Rome'),
                     pd.Timestamp('2024-04-01 07:00', tz='Europe/Rome')]))
        self.assertEqual(select_hdcza_fallback(diary, hdcza).index.tolist(), [1])

    def test_fallback_pipeline_infers_only_selected_vh2015_spts(self):
        from dare_wearables.wrist.sleep import pipeline
        data = pd.concat([epochs([1]*12, start=f'2024-01-0{day} 22:02') for day in (1, 2)], ignore_index=True)
        bouts = sleep_bouts(data)
        hdcza = pl.DataFrame(dict(night_id=[1, 2],
            spt_start=fixture_times(['2024-01-01 22:00', '2024-01-02 22:00']),
            spt_end=fixture_times(['2024-01-01 22:10', '2024-01-02 22:10'])))
        diary = pd.DataFrame(dict(night_id=[1],
            guider_start=[pd.Timestamp('2024-01-01 22:01', tz="Europe/Rome")], guider_end=[pd.Timestamp('2024-01-01 22:09', tz="Europe/Rome")]))
        seen = []
        def fake_infer(*args, inference_windows, **kwargs):
            seen.extend(inference_windows.to_dict('records'))
            return dict(epochs=data, boundary_bouts=bouts, raw_sleep_bouts=bouts,
                        runtime={}, inference_windows=inference_windows)
        with patch.object(pipeline, 'vh2018_spt', return_value={'spt_windows': hdcza}), \
             patch.object(pipeline, 'vh2015_sib', return_value={'sib_bouts': pl.from_pandas(bouts)}), \
             patch.object(pipeline, '_load_optional_guider_csv', side_effect=[diary]*4), \
             patch('dare_wearables.wrist.sleep.sleepnet.prepare_sleepnet_input', return_value=None), \
             patch('dare_wearables.wrist.sleep.sleepnet.run_sleepnet', side_effect=fake_infer):
            for algorithm in ('vh2015', 'sleepnet'):
                result = pipeline.run_sleep_pipeline_gp_from_preprocessed(
                    prepared(), pd.DataFrame(), pd.DataFrame(), {}, EMPTY_NW,
                    participant='900001', sleep_wake_algorithm=algorithm,
                    sleepnet_session=object(), guider_policy='diary_then_hdcza')
                table = result['sleep_output_all_df'].sort_values('guider_start')
                self.assertEqual(table.guider_source.tolist(), ['sleep_diary', 'HDCZA'])
                self.assertTrue(result['sleep_outputs_by_source']['lower_back_tib'].empty)
                self.assertEqual(result['info']['guider_policy'], 'diary_then_hdcza')
        # Context edges come from VH2015 bouts, not the broader raw guiders.
        self.assertEqual(sorted(row['spt_start'] for row in seen), data.groupby(data.start.dt.date).start.min().tolist())
        self.assertTrue(all(row['spt_end']-row['spt_start'] == pd.Timedelta(minutes=6) for row in seen))

    def test_nights_without_sustained_sleep_stay_in_empty_pair_reports(self):
        import hashlib, json
        from dare_wearables.wrist.sleep import comparison
        data = epochs([0]*20)
        guider = pd.DataFrame(dict(night_id=[1], start=[data.start.min()], end=[data.end.max()]))
        out, _, _ = compute_sleepnet_from_guider(guider, sleep_bouts(data), data, EMPTY_NW)
        out['guider_source'] = 'HDCZA'
        config = comparison.ComparisonConfig(Path('/synthetic'), Path('/synthetic'))
        result = dict(sleep_output_all_df=out, nonwear_df=EMPTY_NW, unknown_support_df=EMPTY_NW,
                      info=dict(start_time=data.start.min(), end_time=data.end.max(), accel_freq_hz=32.))
        table = comparison._nightly(result, config, '900001')
        self.assertFalse(table.eligible.iloc[0])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run/'subjects/900001'
            folder.mkdir(parents=True)
            for algorithm in ('vh2015', 'sleepnet'):
                table.to_csv(folder/f'{algorithm}_nightly.csv', index=False)
            (folder/'complete.json').write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}))
            report = comparison.build_reports(run)
            self.assertEqual(len(report['paired']), 1)
            self.assertFalse(report['paired'].paired_eligible.iloc[0])
            self.assertTrue(report['participants'].empty)

    def test_notebook_runner_reuses_shared_preprocessing_and_verified_pilot(self):
        from dare_wearables.wrist.sleep import comparison, pipeline
        data = epochs([1]*10 + [0]*2 + [1]*10)
        bouts = sleep_bouts(data)
        sn = dict(epochs=data, boundary_bouts=bouts, raw_sleep_bouts=bouts, runtime={"synthetic": True},
                  inference_windows=pd.DataFrame(columns=['spt_start', 'spt_end']))
        hdcza = pl.DataFrame(dict(night_id=[1], spt_start=[data.start.min()], spt_end=[data.end.max()]))
        shared = dict(calibrated_df=prepared(), acc_df=pd.DataFrame(), temp_df=pd.DataFrame(), nonwear_df=EMPTY_NW,
                      fs=32., info=dict(start_time=data.start.min(), end_time=data.end.max(), accel_freq_hz=32.))
        class FakeSession:
            report = {"synthetic": True}
            def __init__(self, *args): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base = root / 'silver/900001/T0/Empatica'
            base.mkdir(parents=True)
            (base/'acc.parquet').write_text('synthetic placeholder')
            (base/'temp.parquet').write_text('synthetic placeholder')
            config = comparison.ComparisonConfig(root/'silver', root/'comparison',
                guider_policy='diary_then_hdcza',
                sleepnet=SleepNetOptions(root/'silver', root/'silver', root/'silver'))
            run, inv = comparison.create_run(config)
            import json
            manifest = json.loads((run/'manifest.json').read_text())
            self.assertEqual(manifest['configuration']['guider_policy'], 'diary_then_hdcza')
            with patch.object(comparison, 'SleepNetSession', FakeSession), \
                 patch.object(comparison, 'preprocess_empatica_recording', return_value=shared) as prep, \
                 patch.object(pipeline, 'vh2018_spt', return_value={"spt_windows": hdcza}), \
                 patch.object(pipeline, 'vh2015_sib', return_value={"sib_bouts": pl.from_pandas(bouts)}), \
                 patch('dare_wearables.wrist.sleep.sleepnet.run_sleepnet', return_value=sn):
                report = comparison.run_comparison(config, run, participants=['900001'])
                self.assertEqual(prep.call_count, 1)
                info = pd.read_csv(run/'subjects/900001/sleepnet/recording_info.csv')
                self.assertEqual(info.guider_policy.iloc[0], 'diary_then_hdcza')
                self.assertEqual(len(report['paired']), 1)
                self.assertTrue(report['paired'].paired_eligible.iloc[0])
                self.assertEqual(report['paired'].delta_tst_min.iloc[0], 0)
                self.assertFalse(report['participants'].meets_night_minimum.iloc[0])
                comparison.run_comparison(config, run)
                self.assertEqual(prep.call_count, 1)
            # Corrupt files cannot be reused or silently remain in summaries.
            (run/'subjects/900001/sleepnet_nightly.csv').write_text('damaged')
            report = comparison.build_reports(run)
            self.assertTrue(report['paired'].empty)
            self.assertFalse((run/'paired_nights.csv').exists())
            (base/'acc.parquet').write_text('changed synthetic source')
            with self.assertRaises(ValueError):
                comparison.create_run(config, resume_dir=run)

    def test_incomplete_sleepnet_nights_do_not_inflate_aggregation_counts(self):
        from dare_wearables.aggregation.sleep import _valid_sleep_rows
        frame = pd.DataFrame(dict(guider_source=['HDCZA', 'HDCZA'], spt_found=[True, True],
                                  sleep_metrics_complete=[True, False]))
        self.assertEqual(len(_valid_sleep_rows(frame)), 1)
        frame['sleep_metrics_available'] = True
        self.assertEqual(len(_valid_sleep_rows(frame)), 2)

    def test_scored_metrics_are_eligible_with_incomplete_prediction_coverage(self):
        from dare_wearables.wrist.sleep import comparison
        data = epochs([1]*10 + [pd.NA] + [1]*10)
        bouts = sleep_bouts(data)
        guider = pd.DataFrame(dict(night_id=[1], start=[data.start.min()], end=[data.end.max()]))
        result, _, _ = compute_sleepnet_from_guider(guider, bouts, data, EMPTY_NW)
        result['guider_source'] = 'sleep_diary'
        config = comparison.ComparisonConfig(Path('/synthetic'), Path('/synthetic'))
        table = comparison._nightly(dict(sleep_output_all_df=result, nonwear_df=EMPTY_NW, unknown_support_df=EMPTY_NW,
            info=dict(start_time=data.start.min(), end_time=data.end.max(), accel_freq_hz=32.)), config, '900001')
        self.assertTrue(table.eligible.iloc[0])
        self.assertFalse(table.sleep_metrics_complete.iloc[0])
        self.assertEqual(table.tst_min.iloc[0], 10)
        self.assertEqual(table.waso_min.iloc[0], 0)

    def test_comparison_wear_uses_shared_raw_unknown_support_outside_spt(self):
        from dare_wearables.wrist.sleep import comparison
        start = pd.Timestamp("2025-01-01 22:00Z")
        end = start + pd.Timedelta(hours=8)
        short_end = end - pd.Timedelta(hours=2)
        table = pd.DataFrame({"guider_source": ["sleep_diary"], "night_id": [1],
            "guider_start": [start], "guider_end": [end], "spt_start": [start],
            "spt_end": [short_end], "spt_found": [True], "TST": [pd.Timedelta(hours=6)],
            "WASO": [pd.Timedelta(0)], "spt_dur": [pd.Timedelta(hours=6)]})
        result = {"sleep_output_all_df": table, "nonwear_df": EMPTY_NW,
                  "unknown_support_df": pd.DataFrame({"start": [short_end], "end": [end]}),
                  "info": {"start_time": start, "end_time": end, "accel_freq_hz": 32.}}
        config = comparison.ComparisonConfig(Path('/synthetic'), Path('/synthetic'))
        assessed = comparison._nightly(result, config, '900001').iloc[0]
        self.assertEqual(assessed.spt_wear_fraction, 1)
        self.assertEqual(assessed.guider_wear_fraction, .75)
        self.assertFalse(assessed.eligible)

    def test_shared_pipeline_sleepnet_uses_raw_labels_and_same_guider_rules(self):
        from dare_wearables.wrist.sleep import pipeline
        data = epochs([1]*10 + [0]*2 + [1]*4 + [0]*2 + [1]*10)
        bouts = sleep_bouts(data)
        sn = dict(epochs=data, boundary_bouts=bouts.loc[bouts.duration >= pd.Timedelta(minutes=5)],
                  raw_sleep_bouts=bouts, runtime={"synthetic": True},
                  inference_windows=pd.DataFrame(columns=['spt_start', 'spt_end']))
        hdcza = pl.DataFrame(dict(night_id=[1], spt_start=[data.start.min()], spt_end=[data.end.max()]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'vh2018_spt', return_value={"spt_windows": hdcza}), \
             patch('dare_wearables.wrist.sleep.sleepnet.run_sleepnet', return_value=sn) as infer, \
             patch.object(pipeline, 'vh2015_sib', return_value={'sib_bouts': pl.from_pandas(bouts)}) as vh:
            out = pipeline.run_sleep_pipeline_gp_from_preprocessed(prepared(), pd.DataFrame(), pd.DataFrame(), {}, EMPTY_NW,
                participant="900001", sleep_wake_algorithm="sleepnet", sleepnet_session=object(), save_folder=tmp)
            self.assertEqual(vh.call_count, 1)
            window = infer.call_args_list[0].kwargs['inference_windows'].iloc[0]
            self.assertEqual(window.spt_start, data.start.min())
            self.assertEqual(window.spt_end, data.end.max())
            self.assertEqual(out["sleep_output_df"].iloc[0].TST, pd.Timedelta(minutes=12))
            self.assertTrue((Path(tmp)/'sleep_sleepnet_epochs.csv').exists())
            self.assertTrue((Path(tmp)/'sleep_sleepnet_runtime.json').exists())

    def test_each_guider_uses_its_own_final_vh2015_spt_and_saves_predictions(self):
        from dare_wearables.wrist.sleep import pipeline
        def at(value): return pd.Timestamp('2024-01-01 '+value, tz='Europe/Rome')
        bouts = pd.DataFrame(dict(start=[at('22:02'), at('22:12'), at('22:22')],
                                  end=[at('22:08'), at('22:18'), at('22:28')]))
        bouts['duration'] = bouts.end-bouts.start
        hdcza = pl.DataFrame(dict(night_id=[1], spt_start=[at('22:00')], spt_end=[at('22:30')]))
        diary = pd.DataFrame(dict(night_id=[1], guider_start=[at('22:10')], guider_end=[at('22:20')]))
        lowerback = pd.DataFrame(dict(night_id=[1], guider_start=[at('22:21')], guider_end=[at('22:29')]))
        class Fake:
            report = {'synthetic': True}
            counts = []
            def infer(self, x, pid):
                self.counts.append(len(x))
                return np.ones(len(x), dtype=int), np.tile([0, 1, 0, 0, 0], (len(x), 1))
        runtime = Fake()
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(pipeline, 'vh2018_spt', return_value={'spt_windows': hdcza}), \
             patch.object(pipeline, 'vh2015_sib', return_value={'sib_bouts': pl.from_pandas(bouts)}), \
             patch.object(pipeline, '_load_optional_guider_csv', side_effect=[diary, lowerback]):
            out = pipeline.run_sleep_pipeline_gp_from_preprocessed(
                prepared(1800), pd.DataFrame(), pd.DataFrame(), {}, EMPTY_NW,
                participant='900001', sleep_wake_algorithm='sleepnet', sleepnet_session=runtime, save_folder=tmp)
            self.assertEqual(runtime.counts, [52, 12, 12])
            for source, start, end in [('HDCZA', '22:02', '22:28'), ('sleep_diary', '22:12', '22:18'),
                                       ('lower_back_tib', '22:22', '22:28')]:
                result = out['sleepnet_results_by_source'][source]
                scored = result['epochs'].loc[result['epochs'].status.eq('scored')]
                self.assertEqual(scored.start.min(), at(start))
                self.assertEqual(scored.end.max(), at(end))
                path = Path(tmp)/f'sleep_sleepnet_epochs_{source.lower()}.csv'
                self.assertTrue(path.is_file())

    def test_config_exposes_both_cohorts_without_changing_default(self):
        from fallspredict_gp_pipeline.config import EmpaticaSleepConfig
        from fallspredict_pipeline.config import RavennaSleepConfig
        self.assertEqual(EmpaticaSleepConfig(Path('/synthetic'), Path('/synthetic')).sleep_wake_algorithm, "vh2015")
        self.assertEqual(RavennaSleepConfig(Path('/synthetic'), Path('/synthetic')).sleep_wake_algorithm, "vh2015")

    def test_pairing_retains_failed_windows_and_signed_differences(self):
        from dare_wearables.wrist.sleep.comparison import pair_nights, METRICS
        row = dict(participant="900001", visit="T0", guider_source="HDCZA", guider_start="2024-01-01 22:00",
                   guider_end="2024-01-02 06:00", spt_start="2024-01-01 22:10", spt_end="2024-01-02 05:50", eligible=True)
        row.update({name: 10. for name in METRICS})
        vh, sn = pd.DataFrame([row]), pd.DataFrame([row])
        sn["tst_min"] = 12.
        paired = pair_nights(vh, sn)
        self.assertEqual(paired.delta_tst_min.iloc[0], 2.)
        sn["eligible"] = False
        paired = pair_nights(vh, sn)
        self.assertFalse(paired.paired_eligible.iloc[0])
        self.assertTrue(pd.isna(paired.delta_tst_min.iloc[0]))


if __name__ == "__main__":
    unittest.main()
