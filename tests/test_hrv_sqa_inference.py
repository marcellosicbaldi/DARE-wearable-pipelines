"""SQA native-time invariants and opt-in released-model synthetic smoke test."""
import os
from pathlib import Path
import unittest

import numpy as np

from dare_wearables.wrist.heart_rate_variability.sqa import (
    _regular_grid, _window_starts, infer_quality, load_sqa,
)


class SqaTimeTests(unittest.TestCase):
    def test_gaps_require_separate_inference_supports(self):
        times = np.arange(20*64)/64
        self.assertEqual(_regular_grid(times), 1/64)
        with self.assertRaisesRegex(ValueError, "split timestamp gaps"):
            _regular_grid(np.delete(times, 400))

    def test_tail_uses_full_model_context_and_short_support_is_refused(self):
        starts = _window_starts(30*64+13, 10*64, 5*64)
        self.assertEqual(starts[-1], 20*64+13)
        self.assertTrue(np.all(starts+10*64 <= 30*64+13))
        with self.assertRaisesRegex(ValueError, "shorter"):
            _window_starts(9*64, 10*64, 5*64)


@unittest.skipUnless(os.environ.get("DARE_SQA_MODEL_CACHE"), "set DARE_SQA_MODEL_CACHE for released-model synthetic validation")
class ReleasedSqaTests(unittest.TestCase):
    def test_released_weights_determinism_flat_signal_and_missing_sample(self):
        model, config, report = load_sqa(Path(os.environ["DARE_SQA_MODEL_CACHE"]))
        self.assertTrue(report["all_inference_weights_loaded"])
        times = np.arange(30*64)/64
        values = np.sin(2*np.pi*times)+.2*np.sin(4*np.pi*times)
        def run(signal):
            return infer_quality(signal, times, model, config, progress=lambda _: None)
        first, windows = run(values)
        second, _ = run(values)
        self.assertEqual(len(windows), 5)
        self.assertEqual(len(first), len(times))
        self.assertTrue(first.artifact_score.between(0, 1).all())
        np.testing.assert_array_equal(first.artifact_score, second.artifact_score)
        flat, _ = run(np.ones(len(times)))
        self.assertTrue(flat.artifact_score.isna().all())
        values[10*64] = np.nan
        missing, contexts = run(values)
        self.assertTrue(np.isnan(missing.artifact_score.iloc[10*64]))
        self.assertTrue(contexts.status.eq("nonfinite_input_window").any())
        self.assertTrue(missing.artifact_score.iloc[-1:].notna().all())


if __name__ == "__main__":
    unittest.main()
