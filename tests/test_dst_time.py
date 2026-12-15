"""Acquisition, DST, unknown-support and cross-device timestamp regressions."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import polars as pl

from dare_wearables.common.time import (
    UncertainTimeError, acquisition_index, device_clock_to_utc, instant,
    local_day_bounds, local_labels, mark_unknown_sleep, observation_gaps,
    parse_times, read_signal_parquet, resolve_duplicates,
    exclude_phase_overlaps,
)
from dare_wearables.wrist.data_io.empatica import convert_empatica_avro_files
from dare_wearables.lower_back.io.mcroberts_loader import read_dp7_as_dataframe_fast
from dare_wearables.lower_back.io.timestamp_quality import TimestampOptions, processing_segments
from test_empatica_conversion import record, write_avro
from test_timestamp_recovery import recording
from test_omx_timestamps import packet


FIXTURE_CLOCK = dict(clock_basis="utc", clock_evidence="Synthetic fixture defines UTC explicitly.")


class DSTTimeTests(unittest.TestCase):
    def test_spring_and_autumn_reconstruct_raw_instants_ignoring_wrong_file_offset(self):
        for start in ("2025-03-30T00:59:58Z", "2025-10-26T00:59:58Z"):
            with self.subTest(start=start), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                utc = pd.Timestamp(start)
                raw = record(utc.value // 1000, offset=12345)
                source = write_avro(root/"raw.avro", [raw])
                result = convert_empatica_avro_files([source], root/"utc")
                acc = pd.read_parquet(root/"utc/acc.parquet")
                pd.testing.assert_index_equal(acc.index, pd.date_range(utc, periods=320, freq="15625us"), check_names=False)
                self.assertEqual(str(acc.index.tz), "UTC")
                self.assertFalse(result["file_timezone_applied"])
                self.assertTrue(all(r["file_offset_disagrees"] for r in result["acquisition_anchors"]))
                self.assertEqual((acc.index[-1]-acc.index[0]).total_seconds(), 319/64)

    def test_both_autumn_occurrences_round_trip_as_distinct_instants(self):
        utc = pd.date_range("2025-10-26T00:00Z", periods=121, freq="min")
        rome = utc.tz_convert("Europe/Rome")
        self.assertTrue(rome.tz_localize(None).duplicated().any())
        self.assertFalse(utc.has_duplicates)
        pd.testing.assert_index_equal(rome.tz_convert("UTC"), utc)
        parsed = parse_times(pd.Series([rome[0].isoformat(), rome[60].isoformat()]))
        self.assertEqual((parsed.iloc[1]-parsed.iloc[0]).total_seconds(), 3600)

    def test_ambiguous_and_nonexistent_diary_times_need_explicit_evidence(self):
        for value in ("2025-03-30 02:15", "2025-10-26 02:15"):
            with self.assertRaises(UncertainTimeError):
                instant(value, naive_zone="Europe/Rome", role="diary")
        self.assertEqual(instant("2025-10-26T02:15:00+02:00"), pd.Timestamp("2025-10-26T00:15Z"))
        unknown = parse_times(pd.Series(["2025-03-30 02:15"]), naive_zone="Europe/Rome", errors="coerce")
        self.assertTrue(unknown.isna().all())
        self.assertEqual(len(unknown.attrs["unknown_time"]), 1)

    def test_native_rate_and_independent_stream_start_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = record(acc_fs=32)
            raw["rawData"]["accelerometer"]["samplingFrequency"] = 32.067891234
            raw["rawData"]["temperature"]["timestampStart"] += 500_000
            source = write_avro(root/"raw.avro", [raw])
            convert_empatica_avro_files([source], root/"utc")
            acc = pd.read_parquet(root/"utc/acc.parquet")
            ppg = pd.read_parquet(root/"utc/ppg.parquet")
            temp = pd.read_parquet(root/"utc/temp.parquet")
            self.assertEqual((len(acc),len(ppg),len(temp)), (160,320,5))
            self.assertEqual((temp.index[0]-acc.index[0]).total_seconds(), .5)
            pd.testing.assert_index_equal(acc.index, acquisition_index(
                raw["rawData"]["accelerometer"]["timestampStart"], 32.067891234, 160), check_names=False)
            np.testing.assert_array_equal(acc.to_numpy(), np.tile([0.,-.5,1.],(160,1)))

    def test_duplicates_are_classified_per_stream_with_conflicting_support_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            original=record()
            conflicting=deepcopy(original)
            conflicting["rawData"]["accelerometer"]["x"][10]=20
            source=write_avro(root/"raw.avro",[original,conflicting])
            result=convert_empatica_avro_files([source],root/"utc")
            acc=pd.read_parquet(root/"utc/acc.parquet")
            ppg=pd.read_parquet(root/"utc/ppg.parquet")
            self.assertEqual((len(acc),len(ppg)),(319,320))
            self.assertEqual(result["duplicate_audit"]["acc"]["conflicting_rows_excluded"],2)
            self.assertEqual(result["duplicate_audit"]["ppg"]["identical_rows_collapsed"],320)
            unknown=pd.read_csv(root/"utc/time_invalid_intervals.csv")
            self.assertEqual(unknown.stream.tolist(),["acc"])
            gaps=observation_gaps(acc.index,frequency=64)
            self.assertEqual(len(gaps),1)
            self.assertEqual((gaps.end.iloc[0]-gaps.start.iloc[0]).total_seconds(),1/64)

    def test_backward_source_arrival_is_audited_and_utc_anchors_order_independent_files(self):
        idx=pd.to_datetime(["2025-01-01T00:01Z","2025-01-01T00:00Z"],utc=True)
        resolved,audit=resolve_duplicates(pd.DataFrame({"x":[1,2]},index=idx),frequency=1)
        self.assertEqual(audit["backward_source_arrivals"],1)
        self.assertEqual(resolved.x.tolist(),[2,1])

    def test_overlapping_different_acquisition_grids_are_unknown_not_interleaved(self):
        left=pd.DataFrame({"x":range(4)}, index=pd.date_range("2025-01-01",periods=4,freq="s",tz="UTC"))
        right=left.copy()
        right.index=right.index+pd.Timedelta(milliseconds=500)
        ledger=[{"native_frequency":1.,"file":"left"},{"native_frequency":1.,"file":"right"}]
        retained,unknown=exclude_phase_overlaps([left,right],ledger)
        self.assertEqual(len(unknown),1)
        self.assertEqual(unknown[0]["reason"],"unresolved_overlapping_acquisition_grids")
        self.assertEqual(retained[0].index.tolist(),[left.index[0]])
        self.assertTrue(retained[1].empty)
        repeated,unknown=exclude_phase_overlaps([left,left.copy()],ledger)
        self.assertFalse(unknown)
        resolved,audit=resolve_duplicates(pd.concat(repeated),frequency=1)
        self.assertEqual(audit["identical_rows_collapsed"],4)
        self.assertEqual(len(resolved),4)
        adjacent=left.copy()
        adjacent.index=adjacent.index+pd.Timedelta(seconds=4)-pd.Timedelta(microseconds=1)
        retained,unknown=exclude_phase_overlaps([left,adjacent],ledger)
        self.assertFalse(unknown)
        self.assertEqual(sum(map(len,retained)),8)

    def test_naive_silver_is_rejected_before_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"legacy.parquet"
            pd.DataFrame({"x":[1]},index=pd.date_range("2025-01-01",periods=1)).to_parquet(path)
            with self.assertRaises(UncertainTimeError):
                read_signal_parquet(path)

    def test_rome_calendar_days_and_noon_windows_have_correct_elapsed_hours(self):
        for day,hours in (("2025-03-30",23),("2025-10-26",25),("2025-02-01",24)):
            left,right=local_day_bounds(day)
            self.assertEqual((right-left).total_seconds()/3600,hours)
            self.assertEqual(left.tz_convert("Europe/Rome").hour,0)
        left,right=local_day_bounds("2025-03-29",border_hours=12)
        self.assertEqual((right-left).total_seconds()/3600,23)
        labels=local_labels(pd.to_datetime(["2025-03-30T09:30Z","2025-03-30T10:30Z"]),border_hours=12)
        self.assertEqual(list(map(str,labels)),["2025-03-29","2025-03-30"])

    def test_protocol_limit_remains_168_elapsed_hours(self):
        start=instant("2025-03-28 12:00",naive_zone="Europe/Rome")
        stop=start+pd.Timedelta(hours=168)
        self.assertEqual((stop-start).total_seconds(),168*3600)
        self.assertEqual(stop.tz_convert("Europe/Rome").hour,13)

    def test_unknown_sleep_support_is_not_wake_or_an_awakening(self):
        start=pd.Timestamp("2025-03-29T23:00Z")
        table=pd.DataFrame({"spt_start":[start],"spt_end":[start+pd.Timedelta(hours=8)],
                            "WASO":[pd.Timedelta(hours=1)],"n_awakenings":[2],"sleep_efficiency":[.8]})
        unknown=pd.DataFrame({"start":[start+pd.Timedelta(hours=2)],
                              "end":[start+pd.Timedelta(hours=3)]})
        out=mark_unknown_sleep(table,unknown)
        self.assertEqual(out.unknown_time_seconds.iloc[0],3600.)
        self.assertTrue(out.WASO.isna().all())
        self.assertTrue(out.n_awakenings.isna().all())

    def test_hdcza_uses_local_noon_labels_with_utc_epoch_arithmetic(self):
        from dare_wearables.wrist.sleep.vh2018_spt import _prepare_angle_epoch_table_pl
        times=pd.date_range("2025-03-30T09:59:55Z",periods=3,freq="5s")
        table=pl.from_pandas(pd.DataFrame({"ts":times,"z_angle_5s":1.}))
        result=_prepare_angle_epoch_table_pl(table).to_pandas()
        self.assertEqual(result.analysis_date_noon.astype(str).tolist(),
                         ["2025-03-29","2025-03-30","2025-03-30"])
        self.assertEqual(str(result.ts.dt.tz),"UTC")

    def test_circadian_completeness_uses_local_dayborder_across_dst(self):
        from dare_wearables.wrist.circadian.metrics import build_minute_table, summarize_days
        from dare_wearables.wrist.circadian.activity_intensity import build_epoch_table, summarize_epoch_days
        for day,hours in (("2025-03-29",23),("2025-10-25",25),("2025-02-01",24)):
            start,end=local_day_bounds(day,border_hours=12)
            data=pl.from_pandas(pd.DataFrame({"time":pd.date_range(start,end,freq="min",inclusive="left"),
                                            "x_cal":0.,"y_cal":0.,"z_cal":1.}))
            minutes=build_minute_table(data,None,dayborder_hours=12)
            summary=summarize_days(minutes,require_full_24h=True)
            self.assertEqual(summary.expected_minutes.tolist(),[hours*60])
            self.assertTrue(summary.is_full_24h.all())
            epochs=build_epoch_table(data,None,epoch_seconds=60,dayborder_hours=12)
            summary=summarize_epoch_days(epochs,epoch_seconds=60,require_full_24h=True)
            self.assertEqual(summary.expected_epochs.tolist(),[hours*60])
            self.assertTrue(summary.is_full_24h.all())

    def test_lower_back_tib_uses_rome_noon_and_elapsed_duration(self):
        from dare_wearables.lower_back.posture.lying_functions import vanhees_tib_from_bouts
        for day,hours in (("2025-03-29",23),("2025-10-25",25)):
            start,end=local_day_bounds(day,border_hours=12)
            bouts=pd.DataFrame({"start":[start],"end":[end]})
            _,tib=vanhees_tib_from_bouts(bouts)
            self.assertEqual(tib.tib_duration_s.tolist(),[hours*3600.])
            self.assertEqual(tib.day_start.iloc[0].tz_convert("Europe/Rome").hour,12)
            self.assertEqual(str(tib.tib_start.dt.tz),"UTC")

    def test_explicit_unresolved_mcroberts_clock_still_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"raw.OMX"
            payload=packet(b"a",0)+packet(b"g",0)
            path.write_bytes(payload)
            with self.assertRaises(UncertainTimeError):
                read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(clock_basis='unresolved'))
            frame=read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(**FIXTURE_CLOCK))
            self.assertEqual(str(frame.datetime.dt.tz),"UTC")
            self.assertEqual(frame.datetime.iloc[0],pd.Timestamp("2024-01-01T00:00Z"))
            self.assertEqual(path.read_bytes(),payload)

    def test_verified_fixed_offset_is_constant_across_dst_and_clock_drift_is_not_fitted(self):
        raw=pd.date_range("2025-03-30 01:59:59",periods=3,freq="s")
        utc=device_clock_to_utc(raw,basis="fixed_offset",offset_minutes=60,evidence="test deployment clock log")
        self.assertEqual(np.diff(utc.asi8).tolist(),[1_000_000_000]*2)
        self.assertEqual(utc[1],pd.Timestamp("2025-03-30T01:00Z"))
        with self.assertRaises(UncertainTimeError):
            device_clock_to_utc(raw,basis="unresolved")

    def test_packet_restart_and_real_gap_remain_separate_from_dst(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"restart.OMX"
            path.write_bytes(b"".join(packet(sid,seq,second=second)
                                      for seq,second in ((4,1),(0,11)) for sid in (b"a",b"g")))
            frame=read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(**FIXTURE_CLOCK))
            self.assertEqual(len(frame),160)
            gap=observation_gaps(frame.datetime,frequency=100)
            self.assertEqual(len(gap),1)
            self.assertEqual((gap.end.iloc[0]-gap.start.iloc[0]).total_seconds(),9.2)
            self.assertIsNotNone(processing_segments(frame,100,frame.attrs["timestamp_quality"]))

    def test_mcroberts_per_stream_duplicate_opt_in_preserves_strict_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"duplicates.OMX"
            path.write_bytes(b"".join(packet(sid,seq,second=second,offset=0,count=1)
                                      for seq,second in ((0,1),(1,1),(2,2)) for sid in (b"a",b"g")))
            with self.assertRaisesRegex(ValueError,"strictly increasing"):
                read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(**FIXTURE_CLOCK))
            frame=read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(
                duplicate_policy="exclude_conflicts",**FIXTURE_CLOCK))
            self.assertEqual(len(frame),2)
            for audit in frame.attrs["timestamp_quality"]["duplicate_audit"].values():
                self.assertEqual(audit["identical_rows_collapsed"],1)

    def test_strict_packet_counter_restart_splits_even_with_contiguous_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"restart.OMX"
            path.write_bytes(b"".join(packet(sid,seq,second=second,offset=offset)
                                      for seq,second,offset in ((4,1,0),(0,2,20)) for sid in (b"a",b"g")))
            frame=read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(**FIXTURE_CLOCK))
            self.assertTrue(observation_gaps(frame.datetime,frequency=100).empty)
            quality=frame.attrs["timestamp_quality"]
            self.assertEqual(len(quality["recording_discontinuities"]),2)
            self.assertEqual(processing_segments(frame,100,quality),[[0,80],[80,160]])

    def test_quarantine_keeps_existing_pattern_checks_and_retained_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"raw.OMX";path.write_bytes(recording())
            with self.assertRaisesRegex(ValueError,"strictly increasing"):
                read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(**FIXTURE_CLOCK))
            out=read_dp7_as_dataframe_fast(path,verbose=0,timestamps=TimestampOptions(
                policy="quarantine_bad_anchors",**FIXTURE_CLOCK))
            self.assertEqual(len(out),160)
            self.assertEqual(len(out.attrs["timestamp_quality"]["events"]),2)
            self.assertIsNotNone(processing_segments(out,100,out.attrs["timestamp_quality"]))
            self.assertEqual(str(out.datetime.dt.tz),"UTC")

    def test_cache_signatures_include_the_timestamp_policy(self):
        from dare_wearables.common.output_state import signature
        from unittest.mock import patch
        first=signature({},[])
        with patch("dare_wearables.common.time.TIME_POLICY","different_policy"):
            self.assertNotEqual(signature({},[]),first)


if __name__ == "__main__":
    unittest.main()
