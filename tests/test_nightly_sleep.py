import unittest
import numpy as np
import pandas as pd

from dare_wearables.aggregation.nightly_sleep import select_sleep_nights, aggregate_selected_sleep, attach_selected_sleep
from dare_wearables.aggregation.sleep_selection import add_prioritized_sleep
from dare_wearables.aggregation.analysis_exclusions import AnalysisExclusions, apply_analysis_exclusions


def candidate(date, source='sleep_diary', tst=300, **changes):
    start = pd.Timestamp(date + ' 22:00', tz='Europe/Rome').tz_convert('UTC')
    end = start + pd.Timedelta(hours=8)
    row = dict(subject='0001', visit='T0', guider_source=source, spt_start=start, spt_end=end,
               guider_start=start, guider_end=end, TST=pd.Timedelta(minutes=tst),
               WASO=pd.Timedelta(minutes=40), spt_found=True, sleep_wear_valid=True,
               sleep_time_support_policy='sleep-bounded-unknown-v4', sleep_missing_max_seconds=3600,
               sleep_missing_assume_sleep=True, assumed_sleep_seconds=0)
    row.update(changes)
    return row


class NightlySleepTests(unittest.TestCase):
    def summary(self, rows, method='mean'):
        chosen, audit = select_sleep_nights(pd.DataFrame(rows))
        subjects = pd.DataFrame([{'subject': '0001', 'visit': 'T0'}])
        return aggregate_selected_sleep(chosen, subjects, method=method), chosen, audit

    def test_two_plus_two_nights_pool_and_keep_mixed_provenance(self):
        rows = [candidate(f'2025-01-0{i+1}', 'sleep_diary' if i < 2 else 'HDCZA', tst=t)
                for i, t in enumerate([100, 200, 300, 800])]
        mean, chosen, _ = self.summary(rows)
        median, _, _ = self.summary(rows, 'median')
        self.assertEqual(mean.sleep_tst_min.iloc[0], 350)
        self.assertEqual(median.sleep_tst_min.iloc[0], 250)
        self.assertEqual(mean.sleep_n_valid_nights.iloc[0], 4)
        self.assertEqual(mean.sleep_n_diary_nights.iloc[0], 2)
        self.assertEqual(mean.sleep_n_hdcza_nights.iloc[0], 2)
        self.assertEqual(mean.sleep_source.iloc[0], 'mixed')
        merged = attach_selected_sleep(pd.DataFrame([{'subject': '0001', 'visit': 'T0',
                   'sleep_diary_tst_min': np.nan, 'hdcza_tst_min': np.nan}]), mean)
        self.assertEqual(add_prioritized_sleep(merged).sleep_tst_min.iloc[0], 350)

    def test_unequal_source_weights_are_not_averages_of_subject_averages(self):
        rows = [candidate(f'2025-01-0{i+1}', 'sleep_diary' if i < 3 else 'HDCZA', tst=t)
                for i, t in enumerate([100, 100, 100, 500])]
        self.assertEqual(self.summary(rows)[0].sleep_tst_min.iloc[0], 200)

    def test_diary_preferred_and_missing_metric_does_not_borrow_hdcza(self):
        rows = [candidate(f'2025-01-0{i+1}', WASO=pd.NaT if i < 2 else pd.Timedelta(minutes=40)) for i in range(4)]
        rows += [candidate(f'2025-01-0{i+1}', 'HDCZA', tst=600) for i in range(4)]
        frame, chosen, _ = self.summary(rows)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(frame.sleep_tst_min.iloc[0], 300)
        self.assertEqual(frame.sleep_waso_min_n_valid_nights.iloc[0], 2)
        self.assertTrue(pd.isna(frame.sleep_waso_min.iloc[0]))
        self.assertEqual(frame.sleep_tst_min_n_valid_nights.iloc[0], 4)

    def test_identical_duplicates_ignore_source_night_id(self):
        rows = [candidate(f'2025-01-0{i+1}', night_id=i) for i in range(3)]
        rows += [{**rows[0], 'night_id': 999}]
        frame, chosen, audit = self.summary(rows)
        self.assertEqual(frame.sleep_n_valid_nights.iloc[0], 3)
        self.assertEqual(audit.selection_status.eq('identical_duplicate').sum(), 1)

    def test_conflicting_same_source_is_quarantined_then_fallback(self):
        rows = [candidate('2025-01-01', tst=200), candidate('2025-01-01', tst=400),
                candidate('2025-01-01', 'HDCZA', tst=100)]
        _, chosen, audit = self.summary(rows)
        self.assertEqual(chosen.selected_source.tolist(), ['HDCZA'])
        self.assertEqual(audit.selection_status.eq('conflicting_same_source_night').sum(), 2)
        other = self.summary(list(reversed(rows)))[1]
        pd.testing.assert_series_equal(chosen.spt_start, other.spt_start)

    def test_wear_failure_falls_back_without_changing_metrics(self):
        rows = [candidate('2025-01-01', sleep_wear_valid=False), candidate('2025-01-01', 'HDCZA')]
        self.assertEqual(self.summary(rows)[1].selected_source.tolist(), ['HDCZA'])

    def test_overlapping_different_local_nights_cannot_both_contribute(self):
        first = candidate('2025-01-01', spt_start=pd.Timestamp('2025-01-02 10:00Z'), spt_end=pd.Timestamp('2025-01-02 13:00Z'))
        second = candidate('2025-01-02', spt_start=pd.Timestamp('2025-01-02 12:00Z'), spt_end=pd.Timestamp('2025-01-02 15:00Z'))
        _, chosen, audit = self.summary([first, second])
        self.assertTrue(chosen.empty)
        self.assertEqual(audit.selection_status.eq('conflicting_overlapping_nights').sum(), 2)
        second['guider_source'] = 'HDCZA'
        self.assertEqual(len(self.summary([first, second])[1]), 1)

    def test_dst_noon_windows_are_23_and_25_elapsed_hours(self):
        rows = [candidate('2025-03-29'), candidate('2025-10-25')]
        _, chosen, _ = self.summary(rows)
        self.assertEqual(((chosen.night_end - chosen.night_start).dt.total_seconds()/3600).tolist(), [23, 25])
        self.assertEqual(chosen.night_date.tolist(), ['2025-03-29', '2025-10-25'])
        self.assertEqual(((chosen.spt_end-chosen.spt_start).dt.total_seconds()/3600).tolist(), [8, 8])

    def test_repeated_autumn_local_times_are_distinct_instants_one_night(self):
        row = candidate('2025-10-25', spt_start=pd.Timestamp('2025-10-26 00:30Z'), spt_end=pd.Timestamp('2025-10-26 01:30Z'))
        _, chosen, _ = self.summary([row])
        self.assertEqual(chosen.night_date.iloc[0], '2025-10-25')
        self.assertEqual(chosen.spt_end.iloc[0]-chosen.spt_start.iloc[0], pd.Timedelta(hours=1))
        self.assertEqual(chosen.spt_start.dt.tz_convert('Europe/Rome').dt.hour.iloc[0], 2)
        self.assertEqual(chosen.spt_end.dt.tz_convert('Europe/Rome').dt.hour.iloc[0], 2)

    def test_noon_boundary_uses_wall_time_after_spring_change(self):
        row = candidate('2025-03-30', spt_start=pd.Timestamp('2025-03-30 10:30Z'), spt_end=pd.Timestamp('2025-03-30 11:30Z'))
        self.assertEqual(self.summary([row])[1].night_date.iloc[0], '2025-03-30')

    def test_empty_and_insufficient_nights_keep_provenance_but_not_estimates(self):
        frame, _, _ = self.summary([candidate('2025-01-01')])
        self.assertEqual(frame.sleep_source.iloc[0], 'sleep_diary')
        self.assertTrue(pd.isna(frame.sleep_tst_min.iloc[0]))
        frame, _, _ = self.summary([candidate('2025-01-01', sleep_wear_valid=False)])
        self.assertEqual(frame.sleep_n_selected_nights.iloc[0], 0)

    def test_completely_empty_candidate_table_has_aware_empty_boundaries(self):
        empty = pd.DataFrame(columns=['subject', 'visit', 'guider_source', 'spt_start', 'spt_end', 'sleep_wear_valid'])
        selected, audit = select_sleep_nights(empty)
        self.assertTrue(selected.empty)
        self.assertTrue(audit.empty)
        self.assertEqual(str(selected.night_start.dtype), 'datetime64[ns, UTC]')
        subjects = pd.DataFrame([{'subject': '0001', 'visit': 'T0'}])
        summary = aggregate_selected_sleep(selected, subjects)
        self.assertEqual(summary.sleep_n_selected_nights.iloc[0], 0)
        self.assertTrue(pd.isna(summary.sleep_tst_min.iloc[0]))

    def test_missing_assumption_evidence_is_unknown_while_explicit_zero_is_zero(self):
        candidates = pd.DataFrame([candidate(f'2025-01-0{i+1}') for i in range(3)])
        subjects = candidates[['subject', 'visit']].drop_duplicates()
        for absent in [candidates.drop(columns='assumed_sleep_seconds'),
                       candidates.assign(assumed_sleep_seconds=[0, np.nan, 0])]:
            selected, _ = select_sleep_nights(absent)
            summary = aggregate_selected_sleep(selected, subjects)
            self.assertEqual(summary.sleep_tst_min.iloc[0], 300)
            self.assertTrue(pd.isna(summary.sleep_assumed_sleep_minutes_total.iloc[0]))
            self.assertTrue(pd.isna(summary.sleep_n_assumed_sleep_nights.iloc[0]))
        selected, _ = select_sleep_nights(candidates)
        summary = aggregate_selected_sleep(selected, subjects)
        self.assertEqual(summary.sleep_assumed_sleep_minutes_total.iloc[0], 0)
        self.assertEqual(summary.sleep_n_assumed_sleep_nights.iloc[0], 0)

    def test_final_exclusions_cannot_be_bypassed_by_precomputed_nightly_values(self):
        summary, _, _ = self.summary([candidate(f'2025-01-0{i+1}') for i in range(3)])
        summary['group'] = 'RA'
        summary['sleep_diary_tst_min'] = 300
        summary['sleep_diary_n_valid_nights'] = 3
        result = apply_analysis_exclusions(summary, exclusions=AnalysisExclusions(sleep_circadian_ids=('0001',)))
        self.assertTrue(pd.isna(result.sleep_tst_min.iloc[0]))


if __name__ == '__main__':
    unittest.main()
