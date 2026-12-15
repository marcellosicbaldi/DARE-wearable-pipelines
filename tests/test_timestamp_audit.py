"""A bounded waveform check must not mistake a gap for a clock offset."""
import unittest
import numpy as np
import pandas as pd
from scripts.audit_empatica_silver import match_waveform


class WaveformAuditTests(unittest.TestCase):
    def test_constant_waveform_after_gap_cannot_match_missing_candidate_time(self):
        start=pd.Timestamp("2025-01-01")
        times=pd.date_range(start,periods=10,freq="s").append(
            pd.date_range(start+pd.Timedelta(hours=2),periods=10,freq="s"))
        frame=pd.DataFrame(1.,index=times,columns=["x","y","z"])
        self.assertIsNone(match_waveform(frame,(start+pd.Timedelta(hours=1)).value,np.ones((4,3))))
        self.assertEqual(match_waveform(frame,start.value,np.ones((4,3))), (0.,0))

    def test_clock_anomaly_is_searched_in_source_order_without_sorting(self):
        times=pd.to_datetime(["2025-01-01 01:00","2025-01-01 00:00","2025-01-01 00:00:01"],format="mixed")
        frame=pd.DataFrame(np.arange(9).reshape(3,3),index=times,columns=["x","y","z"])
        original=frame.copy()
        self.assertEqual(match_waveform(frame,times[1].value,frame.iloc[1:].to_numpy()),(0.,1))
        pd.testing.assert_frame_equal(frame,original)


if __name__ == "__main__":
    unittest.main()
