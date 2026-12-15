"""Study-clock policy, source identity, DST, bounded reads and cache boundaries."""
from dataclasses import replace
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import pandas as pd

from dare_wearables.common.output_state import _digest
from dare_wearables.common.time import UncertainTimeError
from dare_wearables.lower_back.io.clock import clock_configuration, resolve_recording_clock
from dare_wearables.lower_back.io.mcroberts_loader import read_dp7_as_dataframe_fast
from dare_wearables.lower_back.io.timestamp_quality import TimestampOptions, processing_segments


def packet(stream, seq, when):
    t = pd.Timestamp(when)
    p = bytearray(512)
    p[:2] = b'd' + stream
    struct.pack_into('<HI', p, 2, 508, seq)
    stamp = ((t.year-2000)<<26)|(t.month<<22)|(t.day<<17)|(t.hour<<12)|(t.minute<<6)|t.second
    struct.pack_into('<I',p,8,stamp)
    struct.pack_into('<H',p,16,100)
    p[18] = 1; p[21] = 0x32
    struct.pack_into('<H',p,22,80)
    # Distinct known payload, equal for all test packets.
    np.frombuffer(p,dtype='<i2',count=240,offset=24)[:] = np.arange(240)
    struct.pack_into('<H',p,510,(-int(np.frombuffer(p,dtype='<u2').sum()))%65536)
    return bytes(p)


class SetupClockTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'synthetic.OMX'

    def write(self, times, sequences=None):
        sequences = sequences if sequences is not None else range(len(times))
        self.source.write_bytes(b''.join(packet(sid,seq,t) for seq,t in zip(sequences,times) for sid in (b'a',b'g')))
        return self.source

    def manifest(self, setup, origin='synthetic setup record', **extras):
        stat = self.source.stat()
        row = dict(source=str(self.source),size_bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
                   setup_time=setup,setup_source=origin,**extras)
        path=self.root/'setups.json'
        path.write_text(json.dumps({'schema':1,'recordings':[row]}))
        return path

    def read(self, **kw):
        return read_dp7_as_dataframe_fast(self.source,verbose=0,**kw)

    def test_spring_native_instants_stay_continuous_and_display_skips(self):
        self.write(['2025-03-26 10:00','2025-03-30 01:59:59','2025-03-30 02:00'])
        before = self.source.read_bytes()
        out=self.read()
        self.assertEqual(out.datetime.iloc[160],pd.Timestamp('2025-03-30T01:00Z'))
        self.assertEqual(out.datetime.iloc[160].tz_convert('Europe/Rome').hour,3)
        self.assertEqual(out.datetime.iloc[159].tz_convert('Europe/Rome').hour,1)
        self.assertEqual(out.datetime.iloc[160]-out.datetime.iloc[159],pd.Timedelta(milliseconds=210))
        clock=out.attrs['timestamp_quality']['clock_resolution']
        self.assertEqual(clock['utc_offset_minutes'],60)
        self.assertEqual(clock['setup_source'],'recording_start_proxy')
        self.assertEqual(clock['basis_status'],'assumed_study_policy')
        self.assertEqual(self.source.read_bytes(),before)

    def test_autumn_two_0230_occurrences_are_distinct_instants(self):
        self.write(['2025-10-20 10:00','2025-10-26 02:30','2025-10-26 03:30'])
        out=self.read()
        a,b=out.datetime.iloc[80],out.datetime.iloc[160]
        self.assertEqual(b-a,pd.Timedelta(hours=1))
        self.assertEqual(a.tz_convert('Europe/Rome').isoformat(),'2025-10-26T02:30:00+02:00')
        self.assertEqual(b.tz_convert('Europe/Rome').isoformat(),'2025-10-26T02:30:00+01:00')
        self.assertTrue(out.datetime.is_unique)

    def test_bounded_post_dst_read_uses_original_setup_not_chunk_date(self):
        self.write(['2025-10-20 10:00','2025-11-01 10:00'])
        full=self.read(); bounded=self.read(packet_start=2,packet_limit=2)
        pd.testing.assert_series_equal(bounded.datetime,full.datetime.iloc[80:].reset_index(drop=True))
        self.assertEqual(bounded.datetime.iloc[0],pd.Timestamp('2025-11-01T08:00Z'))

    def test_scheduled_start_uses_manifest_setup_date_across_transition(self):
        self.write(['2025-03-30 03:30'])
        path=self.manifest('2025-03-28T15:00:00+01:00',source_sha256=_digest(self.source))
        out=self.read(timestamps=TimestampOptions(setup_manifest=str(path),allow_recording_start_proxy=False))
        self.assertEqual(out.datetime.iloc[0],pd.Timestamp('2025-03-30T02:30Z'))
        self.assertEqual(out.attrs['timestamp_quality']['clock_resolution']['setup_source'],'synthetic setup record')

    def test_unaffected_winter_and_summer_keep_local_clock_values_and_cadence(self):
        for date,offset in [('2025-02-01 10:00',60),('2025-07-01 10:00',120)]:
            self.write([date])
            actual=self.read()
            explicit=self.read(timestamps=TimestampOptions(clock_basis='fixed_offset',utc_offset_minutes=offset,
                                                          clock_evidence='synthetic fixture clock'))
            pd.testing.assert_frame_equal(actual,explicit)
            self.assertEqual(actual.datetime.iloc[0].tz_convert('Europe/Rome').tz_localize(None),pd.Timestamp(date))
            np.testing.assert_array_equal(np.diff(actual.datetime.array.asi8),np.repeat(10_000_000,79))

    def test_counter_restart_keeps_same_offset_and_genuine_gap(self):
        self.write(['2025-03-30 01:59:59','2025-03-30 02:00'],[4,0])
        out=self.read(); quality=out.attrs['timestamp_quality']
        self.assertEqual(quality['utc_offset_minutes'],60)
        self.assertEqual(len(quality['recording_discontinuities']),2)
        self.assertEqual(processing_segments(out,100,quality),[[0,80],[80,160]])
        self.assertAlmostEqual(quality['recording_discontinuities'][0]['gap_seconds'],.2)

    def test_ambiguous_nonexistent_and_reset_setup_proxies_reject(self):
        for date in ['2025-03-30 02:30','2025-10-26 02:30','2000-01-01 00:01']:
            self.write([date])
            with self.subTest(date=date),self.assertRaises(UncertainTimeError): self.read()

    def test_aware_setup_resolves_autumn_ambiguity(self):
        self.write(['2025-10-26 02:30'])
        path=self.manifest('2025-10-26T02:00:00+02:00')
        out=self.read(timestamps=TimestampOptions(setup_manifest=str(path)))
        self.assertEqual(out.datetime.iloc[0],pd.Timestamp('2025-10-26T00:30Z'))

    def test_proxy_disable_and_manifest_missing_entry_do_not_silently_fall_back(self):
        self.write(['2025-02-01 10:00'])
        with self.assertRaises(UncertainTimeError):self.read(timestamps=TimestampOptions(allow_recording_start_proxy=False))
        path=self.root/'empty.json';path.write_text('{"schema":1,"recordings":[]}')
        with self.assertRaisesRegex(UncertainTimeError,'missing'):
            self.read(timestamps=TimestampOptions(setup_manifest=str(path)))

    def test_manifest_binds_source_identity_and_optional_full_hash(self):
        self.write(['2025-02-01 10:00'])
        path=self.manifest('2025-02-01 09:00',source_sha256='wrong')
        with self.assertRaisesRegex(UncertainTimeError,'SHA-256'):self.read(timestamps=TimestampOptions(setup_manifest=str(path)))
        data=json.loads(path.read_text());data['recordings'][0].pop('source_sha256')
        data['recordings'][0]['mtime_ns']-=1;path.write_text(json.dumps(data))
        with self.assertRaisesRegex(UncertainTimeError,'identity mismatch'):self.read(timestamps=TimestampOptions(setup_manifest=str(path)))

    def test_duplicate_entries_and_proxy_laundering_reject(self):
        self.write(['2025-02-01 10:00'])
        path=self.manifest('2025-02-01 10:00',origin='recording_start_proxy')
        with self.assertRaises(UncertainTimeError):
            self.read(timestamps=TimestampOptions(setup_manifest=str(path),allow_recording_start_proxy=False))
        data=json.loads(path.read_text());data['recordings']*=2;path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'Duplicate'):self.read(timestamps=TimestampOptions(setup_manifest=str(path)))

    def test_manifest_contents_and_options_invalidate_cache_signature(self):
        from dare_wearables.lower_back.nonwear.audit import audit_signature
        from dare_wearables.lower_back.nonwear.respiration import RespirationOptions
        self.write(['2025-02-01 10:00'])
        path=self.manifest('2025-02-01 09:00')
        options=TimestampOptions(setup_manifest=str(path))
        first=audit_signature(self.source,RespirationOptions(),timestamps=options)[0]
        self.manifest('2025-07-01 09:00')
        second=audit_signature(self.source,RespirationOptions(),timestamps=options)[0]
        self.assertNotEqual(first,second)
        self.assertNotEqual(clock_configuration(options),clock_configuration(replace(options,allow_recording_start_proxy=False)))

    def test_invalid_first_packet_checksum_rejects_proxy(self):
        self.write(['2025-02-01 10:00'])
        raw=bytearray(self.source.read_bytes());raw[24]^=1;self.source.write_bytes(raw)
        with self.assertRaisesRegex(UncertainTimeError,'first sensor packet'):self.read()

    def test_setup_after_recording_and_mismatched_proxy_are_rejected(self):
        self.write(['2025-02-01 10:00'])
        path=self.manifest('2025-02-01 11:00')
        with self.assertRaisesRegex(UncertainTimeError,'after the first'):
            self.read(timestamps=TimestampOptions(setup_manifest=str(path)))
        self.manifest('2025-02-01 09:00',origin='recording_start_proxy')
        with self.assertRaisesRegex(UncertainTimeError,'does not match'):
            self.read(timestamps=TimestampOptions(setup_manifest=str(path)))

    def test_production_root_guard_preserves_existing_outputs_and_separates_policies(self):
        from dare_wearables.lower_back.io.clock import protect_output_root
        bronze=self.root/'bronze';bronze.mkdir()
        legacy=self.root/'legacy';legacy.mkdir();(legacy/'completed.csv').write_text('untouched')
        with self.assertRaisesRegex(ValueError,'unowned'):
            protect_output_root(legacy,TimestampOptions(),bronze_root=bronze)
        self.assertEqual((legacy/'completed.csv').read_text(),'untouched')
        fresh=self.root/'new_utc_v1'
        protect_output_root(fresh,TimestampOptions(),bronze_root=bronze)
        protect_output_root(fresh,TimestampOptions(),bronze_root=bronze)
        with self.assertRaisesRegex(ValueError,'different clock policy'):
            protect_output_root(fresh,TimestampOptions(allow_recording_start_proxy=False),bronze_root=bronze)
        with self.assertRaisesRegex(ValueError,'separate from bronze'):
            protect_output_root(bronze/'new',TimestampOptions(),bronze_root=bronze)

    def test_readonly_command_writes_manifest_without_running_analysis(self):
        import subprocess
        import sys
        self.write(['2025-02-01 10:00'])
        command=[sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/inspect_mcroberts_clock.py'),
                 '--sources',str(self.source),'--output',str(self.root/'new_audit')]
        result=subprocess.run(command,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        audit=json.loads((self.root/'new_audit/audit.json').read_text())
        self.assertFalse(audit['signals_processed'])
        self.assertFalse(audit['recording_packet_quality_validated'])
        manifest=self.root/'new_audit/setup_manifest.json'
        out=self.read(timestamps=TimestampOptions(setup_manifest=str(manifest)))
        self.assertEqual(out.datetime.iloc[0],pd.Timestamp('2025-02-01T09:00Z'))
        self.assertNotEqual(subprocess.run(command,capture_output=True).returncode,0)


if __name__=='__main__':
    unittest.main()
