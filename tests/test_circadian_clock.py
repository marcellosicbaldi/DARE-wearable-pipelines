"""Synthetic clock exports retain acquisition support and daily selection."""
from pathlib import Path
import json
import tempfile
from unittest import TestCase

import numpy as np
import pandas as pd

from dare_wearables.aggregation.circadian_refresh import FIELDS, TABLES, refresh_circadian_clock
from dare_wearables.common.output_state import _digest
from dare_wearables.wrist.circadian.metrics import compute_l5_m5


def minutes(day, low_start):
    start = pd.Timestamp(day, tz='Europe/Rome')
    stop = start + pd.DateOffset(days=1)
    index = pd.date_range(start.tz_convert('UTC'), stop.tz_convert('UTC'), inclusive='left', freq='min')
    values = np.full(len(index), 5.)
    first = index.get_loc(pd.Timestamp(low_start))
    values[first:first+300] = 0
    values[-380:-80] = 10
    return pd.DataFrame({'analysis_date': day, 'enmo_mg_imputed': values}, index=index.rename('time'))


class ClockTests(TestCase):
    def test_winter_and_summer_clock_hours_and_input_timezone_invariance(self):
        for day, low_start, offset in [('2025-02-01', '2025-02-01T01:10Z', 1),
                                       ('2025-07-01', '2025-07-01T00:10Z', 2)]:
            with self.subTest(day=day):
                frame = minutes(day, low_start)
                before = frame.copy(deep=True)
                local = compute_l5_m5(frame, step_minutes=1)
                utc = compute_l5_m5(frame, step_minutes=1, clock_timezone='UTC')
                self.assertAlmostEqual(local['L5TIME_num'], 26 + 1/6)
                for key in ['L5TIME_num', 'M5TIME_num']:
                    self.assertAlmostEqual(local[key] - utc[key], offset)
                for key in ['L5VALUE', 'M5VALUE']:
                    self.assertEqual(local[key], utc[key])
                rome = frame.copy()
                rome.index = rome.index.tz_convert('Europe/Rome')
                self.assertEqual(local, compute_l5_m5(rome, step_minutes=1))
                pd.testing.assert_frame_equal(frame, before)

    def test_spring_skip_and_both_autumn_occurrences_use_actual_window_instants(self):
        for day, instant, hour, count in [
            ('2025-03-30', '2025-03-30T01:10Z', 3+1/6, 1380),
            ('2025-10-26', '2025-10-26T00:10Z', 2+1/6, 1500),
            ('2025-10-26', '2025-10-26T01:10Z', 2+1/6, 1500),
        ]:
            with self.subTest(instant=instant):
                frame = minutes(day, instant)
                self.assertEqual(len(frame), count)
                self.assertFalse(frame.index.has_duplicates)
                out = compute_l5_m5(frame, step_minutes=1)
                self.assertAlmostEqual(out['L5TIME_num'], 24+hour)
                self.assertEqual(out['L5VALUE'], 0)
                self.assertEqual(len(frame), count)

    def test_transition_average_uses_each_day_offset_and_naive_legacy_is_unchanged(self):
        a = minutes('2025-03-29', '2025-03-29T02:10Z')
        b = minutes('2025-03-30', '2025-03-30T01:10Z')
        frame = pd.concat([a,b])
        out = compute_l5_m5(frame, step_minutes=1)
        utc = compute_l5_m5(frame, step_minutes=1, clock_timezone='UTC')
        self.assertAlmostEqual(out['L5TIME_num']-utc['L5TIME_num'], 1.5)
        naive = a.copy()
        naive.index = naive.index.tz_convert('Europe/Rome').tz_localize(None)
        self.assertEqual(compute_l5_m5(naive, step_minutes=1), compute_l5_m5(a, step_minutes=1))


class RefreshTests(TestCase):
    def fixture(self, root):
        root = root.resolve()
        parent = root/'parent'
        parent.mkdir()
        minute = root/'minutes.csv'
        frame = minutes('2025-03-30', '2025-03-30T01:10Z')
        frame.to_csv(minute)
        legacy = compute_l5_m5(frame, clock_timezone='UTC')
        metrics = root/'metrics.csv'
        pd.DataFrame([legacy | {'unrelated_activity_value': 1.2345678901234567}]).to_csv(metrics,index=False)
        for rel in TABLES:
            p=parent/rel
            p.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame([{'subject':'900001','visit':'T0','group':'BO','unchanged_measurement':'1.234567890123456789',
                           **{'circadian_'+f:legacy[f] for f in FIELDS}},
                          {'subject':'900002','visit':'T0','group':'BO','unchanged_measurement':None,
                           **{'circadian_'+f:None for f in FIELDS}}]).to_csv(p,index=False)
        (parent/'validation.json').write_text('{}')
        (parent/'untouched.txt').write_text('leave these bytes alone')
        proof={'status':'completed','source_files_sha256':{str(metrics):_digest(metrics)},
               'outputs_sha256':{str(p.relative_to(parent)):_digest(p) for p in parent.rglob('*') if p.is_file()}}
        (parent/'combined_gp_manifest.json').write_text(json.dumps(proof))
        inventory=root/'inventory.csv'
        pd.DataFrame([{'subject':'900001','visit':'T0','minute_file':str(minute),'metrics_file':str(metrics)}]).to_csv(inventory,index=False)
        return parent,inventory,minute,metrics

    def test_plan_and_atomic_refresh_preserve_every_other_cell_and_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            parent,inventory,minute,metrics=self.fixture(root)
            before={str(p):_digest(p) for p in root.rglob('*') if p.is_file()}
            plan=refresh_circadian_clock(parent,inventory,root/'new')
            self.assertEqual(plan['participants'],1)
            self.assertFalse((root/'new').exists())
            report=refresh_circadian_clock(parent,inventory,root/'new',execute=True)
            self.assertEqual(report['status'],'completed')
            self.assertTrue(report['validation']['all_other_cells_unchanged'])
            d=pd.read_csv(root/'new'/TABLES[0])
            self.assertAlmostEqual(d.circadian_L5TIME_num.iloc[0],27+1/6)
            self.assertTrue(pd.isna(d.circadian_L5TIME_num.iloc[1]))
            self.assertEqual((root/'new/untouched.txt').read_bytes(),(parent/'untouched.txt').read_bytes())
            for p,h in before.items():self.assertEqual(_digest(p),h)
            m=json.loads((root/'new/combined_gp_manifest.json').read_text())
            for rel,h in m['outputs_sha256'].items():self.assertEqual(_digest(root/'new'/rel),h)
            with self.assertRaises(FileExistsError):refresh_circadian_clock(parent,inventory,root/'new',execute=True)

    def test_parent_tampering_and_overlap_fail_without_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            parent,inventory,_,_=self.fixture(root)
            with self.assertRaises(ValueError):refresh_circadian_clock(parent,inventory,parent/'nested',execute=True)
            (parent/'untouched.txt').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'integrity'):refresh_circadian_clock(parent,inventory,root/'new',execute=True)
            self.assertFalse((root/'new').exists())

    def test_missing_inventory_and_unrelated_minute_evidence_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            parent,inventory,minute,_=self.fixture(root)
            inv=pd.read_csv(inventory,dtype=str)
            inv.iloc[:0].to_csv(inventory,index=False)
            with self.assertRaisesRegex(ValueError,'cover exactly'):refresh_circadian_clock(parent,inventory,root/'new',execute=True)
            inv.to_csv(inventory,index=False)
            d=pd.read_csv(minute)
            d['enmo_mg_imputed']=20
            d.to_csv(minute,index=False)
            with self.assertRaisesRegex(ValueError,'does not reproduce'):refresh_circadian_clock(parent,inventory,root/'new',execute=True)
            self.assertFalse((root/'new').exists())

    def test_naive_and_duplicate_minute_instants_are_not_repaired_by_guessing(self):
        for anomaly in ['naive','duplicate','backwards']:
            with self.subTest(anomaly=anomaly),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                parent,inventory,minute,_=self.fixture(root)
                d=pd.read_csv(minute)
                if anomaly=='naive':d['time']=pd.to_datetime(d.time,utc=True).dt.tz_localize(None)
                elif anomaly=='duplicate':d.loc[1,'time']=d.loc[0,'time']
                else:d=d.iloc[::-1]
                d.to_csv(minute,index=False)
                with self.assertRaises(ValueError):refresh_circadian_clock(parent,inventory,root/'new',execute=True)
                self.assertFalse((root/'new').exists())
