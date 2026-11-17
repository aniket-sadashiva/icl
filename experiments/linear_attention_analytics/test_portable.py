"""Small operational and scientific checks for the standalone handoff."""

from dataclasses import replace
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import torch

from experiment import Config, prompts, train_one
from fit import fit_gain, gain
from model import LinearAttention


class PortableStudyTests(unittest.TestCase):
    def test_prompt_shape_and_hidden_query_label(self) -> None:
        prompt, target = prompts(4, 31, 16, seed=123)
        self.assertEqual(tuple(prompt.shape), (16, 32, 5))
        self.assertEqual(tuple(target.shape), (16,))
        self.assertTrue(torch.equal(prompt[:, -1, -1], torch.zeros(16)))

    def test_initial_prediction_is_cubic_in_weight_scale(self) -> None:
        prompt, _ = prompts(4, 31, 16, seed=123)
        small = LinearAttention(4, 1, .1, seed=300010)
        large = LinearAttention(4, 1, .2, seed=300010)
        torch.testing.assert_close(large(prompt), 8 * small(prompt), rtol=2e-6, atol=1e-8)

    def test_two_parameter_fit_recovers_toy_trace(self) -> None:
        config = Config.read()
        steps = np.arange(0, 2001, 25, dtype=float)
        observed = gain(steps, .12, .017, config.dimension, config.train_context)
        rows = [dict(step=int(step), alpha=float(alpha))
                for step, alpha in zip(steps, observed)]
        fitted = fit_gain(rows, config)
        self.assertAlmostEqual(fitted["initial_factor"], .12, places=5)
        self.assertAlmostEqual(fitted["clock"], .017, places=5)

    def test_operational_cpu_run_is_reused(self) -> None:
        base = Config.read()
        config = replace(base, initializations=(.1,), seeds=(10,),
                         train_prompts=32, validation_prompts=32, batch_size=8,
                         updates=4, evaluate_every=2, checkpoint_every=2,
                         fit_through_update=4, device="cpu", cpu_cores=1)
        with tempfile.TemporaryDirectory(prefix="linear-head-operational-test-") as tmp:
            old = os.environ.get("ICL_ARTIFACT_ROOT")
            os.environ["ICL_ARTIFACT_ROOT"] = tmp
            try:
                first = train_one(config, 10, .1)
                second = train_one(config, 10, .1)
                original = json.loads((first / "summary.json").read_text())
                (first / "summary.json").unlink()
                shutil.copyfile(first / "step-000002.pt", first / "latest.pt")
                resumed = train_one(config, 10, .1)
            finally:
                if old is None:
                    os.environ.pop("ICL_ARTIFACT_ROOT", None)
                else:
                    os.environ["ICL_ARTIFACT_ROOT"] = old
            self.assertEqual(first, second)
            self.assertEqual(first, resumed)
            summary = json.loads((first / "summary.json").read_text())
            self.assertEqual(summary, original)
            self.assertEqual(summary["step"], 4)
            self.assertEqual(summary["processed_prompts"], 32)


if __name__ == "__main__":
    unittest.main()
