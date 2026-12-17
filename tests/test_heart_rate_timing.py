"""HR regressions for native acquisition grids; model inference is mocked."""
from contextlib import ExitStack
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from dare_wearables.wrist.heart_rate import pipeline as hr


def frame(start, count=1024, frequency=64, *, offset_ns=0, boundary_ns=0, acc=False):
    ns = pd.Timestamp(start).value + offset_ns + np.rint(np.arange(count)*1e9/frequency).astype(np.int64)
    ns[count//2:] += boundary_ns
    index = pd.to_datetime(ns, utc=True)
    values = np.arange(count, dtype=float)
    return pd.DataFrame({'x': values, 'y': values+1, 'z': values+2} if acc else {'ppg': values}, index=index)


class HeartRateTimingTests(unittest.TestCase):
    def run_pipeline(self, root, acc, ppg, inference, **kwargs):
        files = {name: root/f'{name}.parquet' for name in ('acc', 'ppg')}
        for path in files.values():
            if not path.exists():
                path.write_bytes(b'synthetic')
        with ExitStack() as stack:
            stack.enter_context(patch.object(hr, 'find_empatica_ppg_acc_files', return_value=files))
            stack.enter_context(patch.object(hr, 'load_acc', return_value=acc))
            stack.enter_context(patch.object(hr, 'load_ppg', return_value=ppg))
            stack.enter_context(patch.dict('sys.modules', {'beliefppg': SimpleNamespace(infer_hr_uncertainty=inference)}))
            return hr.run_heart_rate_pipeline(input_root=root, output_root=root/'output', participant='900001',
                min_good_portion_minutes=0, min_inference_minutes=.1, **kwargs)

    def test_hr_splits_short_reanchors_in_either_stream_across_both_dst_transitions(self):
        for start in ('2025-03-30T00:59:50Z', '2025-10-26T00:59:50Z'):
            for irregular in ('acc', 'ppg'):
                with self.subTest(start=start, irregular=irregular), tempfile.TemporaryDirectory() as tmp:
                    # A 13-ms short interval at the join used to fail the whole recording.
                    acc = frame(start, count=2048, acc=True, boundary_ns=-2_000_000 if irregular == 'acc' else 0)
                    ppg = frame(start, count=2048, boundary_ns=-2_000_000 if irregular == 'ppg' else 0)
                    seen = []
                    def infer(**args):
                        seen.append(args)
                        return np.array([60.]), np.array([1.]), np.array([[0., 2.]])
                    result = self.run_pipeline(Path(tmp), acc, ppg, infer)
                    self.assertEqual(result['status'], 'completed')
                    self.assertEqual(len(seen), 2)
                    output = pd.read_csv(result['output_path'], index_col=0)
                    times = pd.to_datetime(output.index, utc=True, format='mixed')
                    self.assertTrue(times.is_monotonic_increasing)
                    portions = pd.read_csv(result['output_dir']/'hr_portions.csv')
                    for i, args in enumerate(seen):
                        native_ppg = ppg.loc[pd.Timestamp(portions.ppg_start.iloc[i]):pd.Timestamp(portions.ppg_input_last_sample.iloc[i])]
                        native_acc = acc.loc[pd.Timestamp(portions.acc_start.iloc[i]):pd.Timestamp(portions.acc_input_last_sample.iloc[i])]
                        np.testing.assert_array_equal(args['ppg'], native_ppg.values)
                        np.testing.assert_array_equal(args['acc'], native_acc.values)
                        self.assertEqual(times[i], native_ppg.index[64])
                        for native in (native_acc, native_ppg):
                            self.assertTrue(np.allclose(np.diff(native.index.asi8)/1e9, 1/64, rtol=.02, atol=1e-6))
                    audit = json.loads((result['output_dir']/'hr_timing.json').read_text())
                    self.assertEqual(audit['hr_time_policy'], hr.HR_TIME_POLICY)
                    self.assertEqual(audit['predicted_portions'], 2)

    def test_feature_count_mismatch_trims_only_longer_tail(self):
        for longer in ('acc', 'ppg'):
            with self.subTest(longer=longer):
                acc = frame('2025-01-01T00:00Z', count=768 if longer == 'acc' else 767, acc=True)
                ppg = frame(acc.index[0], count=768 if longer == 'ppg' else 767)
                a, p = hr._match_feature_windows(acc, ppg, acc_frequency=64, ppg_frequency=64)
                self.assertEqual((len(a)-512)//128, (len(p)-512)//128)
                pd.testing.assert_frame_equal(a, acc.iloc[:len(a)])
                pd.testing.assert_frame_equal(p, ppg.iloc[:len(p)])
                self.assertEqual(len(a) if longer == 'ppg' else len(p), 767)
                self.assertEqual(len(p) if longer == 'ppg' else len(a), 640)

    def test_regular_inputs_and_different_stream_rates_are_unchanged(self):
        acc = frame('2025-01-01T00:00Z', count=32*12, frequency=32, acc=True)
        ppg = frame(acc.index[0], count=64*12, offset_ns=1000)
        a, p = hr._match_feature_windows(acc, ppg, acc_frequency=32, ppg_frequency=64)
        self.assertIs(a, acc)
        self.assertIs(p, ppg)

    def test_model_receives_equal_spectral_counts_and_native_midpoints(self):
        acc = frame('2025-01-01T00:00Z', count=768, frequency=64.01, acc=True)
        ppg = frame(acc.index[0], count=768)
        seen = []
        def infer(**args):
            self.assertEqual((len(args['acc'])-512)//128, (len(args['ppg'])-512)//128)
            seen.append(args)
            return np.array([60.]), np.array([1.]), np.array([[0., 2.]])
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_pipeline(Path(tmp), acc, ppg, infer)
            self.assertEqual(len(seen), 1)
            audit = pd.read_csv(result['output_dir']/'hr_portions.csv')
            self.assertEqual(audit.acc_tail_samples_trimmed.iloc[0], 128)
            self.assertEqual(audit.ppg_tail_samples_trimmed.iloc[0], 0)
            self.assertEqual(pd.Timestamp(pd.read_csv(result['output_path'], index_col=0).index[0]), ppg.index[64])

    def test_gaps_and_restarts_never_reach_the_same_model_call(self):
        acc = frame('2025-01-01T00:00Z', count=2048, acc=True, boundary_ns=60_000_000_000)
        ppg = frame(acc.index[0], count=2048, boundary_ns=60_000_000_000)
        seen = []
        def infer(**args):
            seen.append(args)
            return np.array([60.]), np.array([1.]), np.array([[0., 2.]])
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_pipeline(Path(tmp), acc, ppg, infer)
            self.assertEqual(len(seen), 2)
            self.assertEqual(result['n_valid_portions'], 2)
        for bad in (pd.concat([acc.iloc[:1], acc]), acc.iloc[::-1], frame(acc.index[0], frequency=128, acc=True)):
            with self.subTest(kind='invalid clock or rate'), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    self.run_pipeline(Path(tmp), bad, ppg, infer)

    def test_policy_and_audit_outputs_invalidate_cache_and_failures_remove_partial_hr(self):
        acc, ppg = frame('2025-01-01T00:00Z', acc=True), frame('2025-01-01T00:00Z')
        seen = []
        def infer(**args):
            seen.append(args)
            return np.array([60.]), np.array([1.]), np.array([[0., 2.]])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_pipeline(root, acc, ppg, infer)
            folder = result['output_dir']
            marker = json.loads((folder/'hr_completion.json').read_text())
            self.assertIn('hr_timing.json', marker['outputs'])
            self.assertIn('hr_portions.csv', marker['outputs'])
            self.run_pipeline(root, acc, ppg, infer)
            self.assertEqual(len(seen), 1)
            (folder/'hr_timing.json').unlink()
            self.run_pipeline(root, acc, ppg, infer)
            self.assertEqual(len(seen), 2)
            with patch.object(hr, 'HR_TIME_POLICY', 'changed-policy'):
                self.run_pipeline(root, acc, ppg, infer)
            self.assertEqual(len(seen), 3)
            def fail(**args):
                raise RuntimeError('synthetic inference failure')
            with self.assertRaisesRegex(RuntimeError, 'synthetic inference'):
                self.run_pipeline(root, acc, ppg, fail, skip_existing=False)
            for name in ('hr_belief.csv', 'hr_completion.json', 'hr_timing.json', 'hr_portions.csv'):
                self.assertFalse((folder/name).exists())

    def test_short_support_stays_unpredicted_with_audit(self):
        acc, ppg = frame('2025-01-01T00:00Z', count=384, acc=True), frame('2025-01-01T00:00Z', count=384)
        def unexpected(**args):
            self.fail('Short support must not reach inference')
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_pipeline(Path(tmp), acc, ppg, unexpected)
            self.assertEqual(result['status'], 'skipped')
            self.assertTrue(pd.read_csv(result['output_path']).empty)
            timing = json.loads((result['output_dir']/'hr_timing.json').read_text())
            self.assertEqual(timing['predicted_portions'], 0)
            self.assertEqual(timing['ppg_samples_in_predicted_portions'], 0)
            self.assertFalse((result['output_dir']/'hr_completion.json').exists())

    def test_pinned_upstream_feature_stacking_accepts_matched_counts(self):
        # Execute upstream's actual window/stack logic with cheap synthetic FFTs;
        # importing TensorFlow or loading a model is unnecessary for this check.
        spec = importlib.util.find_spec('beliefppg')
        if spec is None:
            self.skipTest('Optional heart-rate extra is not installed')
        package = Path(spec.origin).parent
        config = {}
        exec(compile((package/'model/config.py').read_text(), 'beliefppg-config', 'exec'), config)
        self.assertEqual(config['InputConfig'].WINSIZE, hr.SPECTRAL_WINDOW_SECONDS)
        self.assertEqual(config['InputConfig'].STRIDE, hr.SPECTRAL_STRIDE_SECONDS)
        tree = ast.parse((package/'datasets/pipeline_generator.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_session_spec')
        namespace = {'np': np, 'process_window_spec_ppg': lambda window, *args: np.full(64, window.mean()),
                     'process_window_spec_acc': lambda window, *args: np.full(64, window.mean())}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'beliefppg-feature-windows', 'exec'), namespace)
        acc, ppg = frame('2025-01-01T00:00Z', count=768, acc=True), frame('2025-01-01T00:00Z', count=767)
        with self.assertRaises(ValueError):
            namespace['prepare_session_spec'](ppg.values, acc.values, 64, 64, 8, 2, 64, .5, 3.)
        acc, ppg = hr._match_feature_windows(acc, ppg, acc_frequency=64, ppg_frequency=64)
        features = namespace['prepare_session_spec'](ppg.values, acc.values, 64, 64, 8, 2, 64, .5, 3.)
        self.assertEqual(features.shape, (2, 64, 2))


if __name__ == '__main__':
    unittest.main()
