import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from dare_wearables.aggregation.sleep_night_refresh import refresh_sleep_nights, sleepnet_window_audit
from dare_wearables.aggregation.gp_dataset import _Sources
from dare_wearables.common.output_state import _digest
from test_nightly_sleep import candidate


class SavedNightlyRefreshTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent, self.nightly, self.out = (self.root/n for n in ('v3', 'nightly', 'v4'))
        self.parent.mkdir(); self.nightly.mkdir()
        (self.parent/'validation.json').write_text('{"status":"passed"}')
        self.options = dict(max_seconds=3600., max_fraction=None, assume_missing_sleep=True)
        table = pd.DataFrame([dict(subject='0001', visit='T0', group='BO', has_redcap=1,
            sleep_diary_n_valid_nights=2, sleep_diary_tst_min=150, hdcza_tst_min=550,
            sleep_tst_min=999, median_hr_day=75, stable_text='007')])
        for method in ('mean', 'median'):
            for path in [f'aggregation/T0/sleep_T0_{method}.csv', f'aggregation/T0/overall_T0_sleep_{method}.csv',
                         'dataset/fallspredict_bologna_T0'+('' if method=='mean' else '_sleep_median')+'.csv']:
                self.write(self.parent/path, table)
        self.proof(self.parent/'combined_gp_manifest.json', self.parent, dict(status='completed',
            sleep_time_policy='sleep-bounded-unknown-v4', sleep_missing_time=self.options))
        self.rows = [candidate(f'2025-01-0{i+1}', 'sleep_diary' if i < 2 else 'HDCZA', tst=t)
                     for i,t in enumerate([100, 200, 300, 800])]
        self.write(self.nightly/'aggregation/T0/sleep_T0_wear_qc.csv', pd.DataFrame(self.rows))
        self.write(self.nightly/'wrist/0001/T0/Empatica/sleep_circadian/sleep_output_all_guiders.csv', pd.DataFrame(self.rows))
        self.proof(self.nightly/'sleep_policy_refresh.json', self.nightly, dict(status='completed',
            policy='sleep-bounded-unknown-v4', options=self.options))

    def write(self, path, frame):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    def proof(self, path, root, extra):
        path.write_text(json.dumps({**extra,'outputs_sha256': {str(p.relative_to(root)):_digest(p)
            for p in root.rglob('*') if p.is_file() and p!=path}}))

    def test_plan_and_publish_use_nightly_values_and_preserve_sources(self):
        before={p:p.read_bytes() for root in [self.parent,self.nightly] for p in root.rglob('*') if p.is_file()}
        report=refresh_sleep_nights(self.parent,self.nightly,self.out)
        self.assertEqual(report['status'],'planned'); self.assertFalse(self.out.exists())
        report=refresh_sleep_nights(self.parent,self.nightly,self.out,execute=True)
        self.assertEqual(report['status'],'passed')
        mean=pd.read_csv(self.out/'dataset/fallspredict_bologna_T0.csv',dtype={'subject':'string'})
        median=pd.read_csv(self.out/'dataset/fallspredict_bologna_T0_sleep_median.csv')
        self.assertEqual(mean.sleep_tst_min.iloc[0],350)
        self.assertEqual(median.sleep_tst_min.iloc[0],250)
        self.assertEqual(mean.sleep_source.iloc[0],'mixed')
        self.assertEqual(mean.sleep_tst_min_n_valid_nights.iloc[0],4)
        self.assertEqual(mean.median_hr_day.iloc[0],75)
        for path,data in before.items():self.assertEqual(path.read_bytes(),data)
        proof=json.loads((self.out/'combined_gp_manifest.json').read_text())
        for rel,h in proof['outputs_sha256'].items():self.assertEqual(_digest(self.out/rel),h)

    def test_tampering_existing_target_and_overlap_are_rejected(self):
        for destination in [self.parent/'nested',self.nightly/'nested']:
            with self.assertRaises(ValueError):refresh_sleep_nights(self.parent,self.nightly,destination)
        self.out.mkdir()
        with self.assertRaises(ValueError):refresh_sleep_nights(self.parent,self.nightly,self.out)
        self.out.rmdir()
        path=self.nightly/'aggregation/T0/sleep_T0_wear_qc.csv'
        path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'integrity'):refresh_sleep_nights(self.parent,self.nightly,self.out)
        self.assertFalse(self.out.exists())

    def test_sleepnet_requires_exact_spt_context_not_merely_coverage(self):
        run=self.root/'sleepnet';folder=run/'subjects/0001';folder.mkdir(parents=True)
        (run/'manifest.json').write_text('{}')
        first=self.rows[0]
        self.write(folder/'inference_windows.csv',pd.DataFrame([
            {'spt_start':first['spt_start'],'spt_end':first['spt_end']},
            {'spt_start':self.rows[1]['spt_start']-pd.Timedelta(minutes=1),'spt_end':self.rows[1]['spt_end']}]))
        (folder/'sleepnet_epochs.csv').write_text('start,end\n')
        (folder/'runtime.json').write_text('{}')
        (folder/'complete.json').write_text(json.dumps({p.name:_digest(p) for p in folder.iterdir() if p.is_file()}))
        from dare_wearables.aggregation.nightly_sleep import select_sleep_nights
        chosen,_=select_sleep_nights(pd.DataFrame(self.rows))
        audit=sleepnet_window_audit(chosen,run,_Sources())
        self.assertEqual(audit.additional_inference_needed.tolist(),[False,True,True,True])


if __name__=='__main__':unittest.main()
