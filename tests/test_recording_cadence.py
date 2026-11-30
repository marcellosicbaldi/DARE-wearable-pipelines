import unittest

import numpy as np
import pandas as pd

from dare_wearables.common.recording import continuous_intersections


class RecordingCadenceTests(unittest.TestCase):
    def frame(self, *, offset=0, gap_index=None, gap_seconds=.014):
        steps=np.full(128,1/64)
        if gap_index is not None: steps[gap_index]=gap_seconds
        index=pd.Timestamp('2024-01-01')+pd.to_timedelta(np.r_[0,np.cumsum(steps)]+offset,unit='s')
        return pd.DataFrame({'signal':np.arange(len(index))},index=index)

    def portions(self, acc, ppg, **kwargs):
        return continuous_intersections(acc,ppg,acc_frequency=64,ppg_frequency=64,**kwargs)

    def test_irregular_boundary_splits_without_retiming_or_losing_samples(self):
        acc=self.frame(gap_index=63)
        ppg=acc.rename(columns={'signal':'ppg'})
        with self.assertRaisesRegex(ValueError,'sample frequency'):
            self.portions(acc,ppg)
        portions=self.portions(acc,ppg,split_irregular=True)
        self.assertEqual([len(a) for a,p in portions],[64,65])
        pd.testing.assert_frame_equal(pd.concat([a for a,p in portions]),acc)
        pd.testing.assert_frame_equal(pd.concat([p for a,p in portions]),ppg)
        for a,p in portions:
            self.assertTrue(np.allclose(np.diff(a.index.asi8)/1e9,1/64,rtol=.02,atol=1e-6))

    def test_boundaries_from_either_stream_limit_intersections(self):
        regular=self.frame()
        irregular=self.frame(gap_index=63)
        for acc,ppg in [(regular,irregular),(irregular,regular)]:
            with self.subTest(irregular_stream='acc' if acc is irregular else 'ppg'):
                portions=self.portions(acc,ppg,split_irregular=True)
                self.assertEqual(len(portions),2)
                boundary=irregular.index[64]
                self.assertTrue(all(not (a.index[0]<boundary<=a.index[-1]) for a,p in portions))
                self.assertTrue(all(not (p.index[0]<boundary<=p.index[-1]) for a,p in portions))

    def test_wrong_nominal_frequency_is_still_rejected(self):
        wrong=pd.DataFrame({'signal':range(129)},index=pd.date_range('2024-01-01',periods=129,freq='8ms'))
        with self.assertRaisesRegex(ValueError,'sample frequency'):
            self.portions(wrong,wrong,split_irregular=True)

    def test_duplicate_and_reversed_times_remain_errors(self):
        frame=self.frame()
        for invalid in [pd.concat([frame.iloc[:1],frame]),frame.iloc[::-1]]:
            with self.subTest(kind='duplicate' if invalid.index.has_duplicates else 'reversed'):
                with self.assertRaisesRegex(ValueError,'unique, increasing'):
                    self.portions(invalid,frame,split_irregular=True)


if __name__=='__main__': unittest.main()
