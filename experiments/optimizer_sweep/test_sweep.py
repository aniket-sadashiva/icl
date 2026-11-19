"""Equivalence and operational tests for the batched optimizer sweep.

Run from this folder:  python -m unittest -v test_sweep
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import runner  # sets up import paths for Nandan's code
from batched import PromptSet, make_optimizer, orthogonalize, predict
from grid import FULL_GRID, HYPERPARAMETERS, Chunk, Settings, chunks, combinations, eval_steps, smoke_settings
from experiment import Config, prompts, train_one
from model import LinearAttention

torch.use_deterministic_algorithms(True)


def run_row(optimizer: str, **hyper) -> dict:
    row = {name: math.nan for name in HYPERPARAMETERS}
    row.update({k: float(v) for k, v in hyper.items()})
    row["optimizer"] = optimizer
    return row


def nandan_model(weights: torch.Tensor) -> LinearAttention:
    """Nandan's model in float64 holding the given [3,D,D] Q/K/V weights."""
    model = LinearAttention(4, 1, 0.1, 0).double()
    with torch.no_grad():
        for projection, w in zip((model.query, model.key, model.value), weights):
            projection.weight.copy_(w)
    return model


def model_weights(model: LinearAttention) -> torch.Tensor:
    return torch.stack([model.query.weight, model.key.weight, model.value.weight]).detach()


class ModelEquivalence(unittest.TestCase):
    def setUp(self):
        self.prompt, self.target = prompts(4, 31, 64, seed=123)
        self.prompt, self.target = self.prompt.double(), self.target.double()
        self.data = PromptSet(self.prompt, self.target, "cpu", torch.float64)
        self.params = torch.randn(3, 3, 5, 5, generator=torch.Generator().manual_seed(1),
                                  dtype=torch.float64) * 0.5

    def test_predictions_match_nandan_model(self):
        ours = predict(self.params, self.data.features)
        for r in range(3):
            reference = nandan_model(self.params[r])(self.prompt)
            torch.testing.assert_close(ours[r], reference, rtol=1e-12, atol=1e-12)

    def test_gradients_match_nandan_model(self):
        live = self.params.clone().requires_grad_(True)
        per_run = 0.5 * (predict(live, self.data.features)
                         - self.data.target).square().mean(dim=1)
        (grad,) = torch.autograd.grad(per_run.sum(), live)
        for r in range(3):
            model = nandan_model(self.params[r])
            (0.5 * (model(self.prompt) - self.target).square().mean()).backward()
            reference = torch.stack([model.query.weight.grad, model.key.weight.grad, model.value.weight.grad])
            torch.testing.assert_close(grad[r], reference, rtol=1e-12, atol=1e-14)


def train_batched(optimizer: str, rows: list[dict], init: torch.Tensor, prompt, target, steps: int):
    data = PromptSet(prompt, target, "cpu", torch.float64)
    params = init.clone()
    opt = make_optimizer(optimizer, params, rows)
    g = torch.Generator().manual_seed(7)
    for _ in range(steps):
        idx = torch.randint(len(data), (16,), generator=g)
        features, y = data.subset(idx)
        live = params.requires_grad_(True)
        per_run = 0.5 * (predict(live, features) - y).square().mean(dim=1)
        (grad,) = torch.autograd.grad(per_run.sum(), live)
        with torch.no_grad():
            params = opt.step(params.detach(), grad)
    return params


def train_reference(make_opt, weights: torch.Tensor, prompt, target, steps: int, manual_step=None):
    model = nandan_model(weights)
    opt = make_opt(model.parameters()) if make_opt else None
    g = torch.Generator().manual_seed(7)
    for _ in range(steps):
        idx = torch.randint(prompt.shape[0], (16,), generator=g)
        model.zero_grad()
        (0.5 * (model(prompt[idx]) - target[idx]).square().mean()).backward()
        if opt:
            opt.step()
        else:
            manual_step(model)
    return model_weights(model)


class OptimizerEquivalence(unittest.TestCase):
    """Batched optimizers vs torch.optim / reference Muon, float64, 40 real steps."""

    STEPS = 40

    def setUp(self):
        prompt, target = prompts(4, 31, 128, seed=5)
        self.prompt, self.target = prompt.double(), target.double()
        base = torch.randn(3, 5, 5, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        self.init_scale = 0.3
        self.base = base

    def check(self, optimizer, rows, make_reference):
        init = self.init_scale * self.base.expand(len(rows), 3, 5, 5)
        ours = train_batched(optimizer, rows, init, self.prompt, self.target, self.STEPS)
        for r, row in enumerate(rows):
            reference = train_reference(make_reference(row), init[r], self.prompt, self.target, self.STEPS)
            torch.testing.assert_close(ours[r], reference, rtol=1e-9, atol=1e-12, msg=f"{row}")

    def test_sgd(self):
        rows = [run_row("sgd", lr=0.1, momentum=0.0, weight_decay=0.0),
                run_row("sgd", lr=0.05, momentum=0.9, weight_decay=1e-3),
                run_row("sgd", lr=0.01, momentum=0.99, weight_decay=1e-2)]
        self.check("sgd", rows, lambda row: lambda p: torch.optim.SGD(
            p, lr=row["lr"], momentum=row["momentum"], weight_decay=row["weight_decay"], foreach=False))

    def test_adam_is_garg_adam(self):
        rows = [run_row("adam", lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8),
                run_row("adam", lr=1e-3, beta1=0.0, beta2=0.9, eps=1e-12),
                run_row("adam", lr=3e-2, beta1=0.5, beta2=0.9999, eps=1e-4)]
        self.check("adam", rows, lambda row: lambda p: torch.optim.Adam(
            p, lr=row["lr"], betas=(row["beta1"], row["beta2"]), eps=row["eps"], foreach=False))

    def test_adamw(self):
        rows = [run_row("adamw", lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-1),
                run_row("adamw", lr=1e-3, beta1=0.0, beta2=0.9, eps=1e-12, weight_decay=1e-4),
                run_row("adamw", lr=3e-2, beta1=0.95, beta2=0.99, eps=1e-6, weight_decay=1e-2)]
        self.check("adamw", rows, lambda row: lambda p: torch.optim.AdamW(
            p, lr=row["lr"], betas=(row["beta1"], row["beta2"]), eps=row["eps"],
            weight_decay=row["weight_decay"], foreach=False))

    def test_muon_matches_reference_algorithm(self):
        rows = [run_row("muon", lr=1e-2, momentum=0.0, nesterov=0, weight_decay=0.0),
                run_row("muon", lr=3e-2, momentum=0.95, nesterov=1, weight_decay=1e-2),
                run_row("muon", lr=1e-3, momentum=0.9, nesterov=0, weight_decay=1e-1)]
        init = self.init_scale * self.base.expand(len(rows), 3, 5, 5)
        ours = train_batched("muon", rows, init, self.prompt, self.target, self.STEPS)
        for r, row in enumerate(rows):
            buffers = {}

            def step(model, row=row, buffers=buffers):
                # Written from torch 2.9 torch.optim.Muon, one matrix at a time.
                with torch.no_grad():
                    for p in (model.query.weight, model.key.weight, model.value.weight):
                        buf = buffers.setdefault(id(p), torch.zeros_like(p))
                        buf.lerp_(p.grad, 1 - row["momentum"])
                        g = p.grad.lerp(buf, row["momentum"]) if row["nesterov"] else buf
                        x = g / g.norm().clamp(min=1e-7)
                        for _ in range(5):
                            a = x @ x.T
                            x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
                        p.mul_(1 - row["lr"] * row["weight_decay"])
                        p.add_(x, alpha=-row["lr"])

            reference = train_reference(None, init[r], self.prompt, self.target, self.STEPS, step)
            torch.testing.assert_close(ours[r], reference, rtol=1e-9, atol=1e-12, msg=f"{row}")

    @unittest.skipUnless(hasattr(torch.optim, "Muon"), "torch.optim.Muon needs torch >= 2.9")
    def test_muon_close_to_torch_muon(self):
        # torch runs Newton-Schulz in bfloat16, so agreement is only approximate.
        rows = [run_row("muon", lr=1e-2, momentum=0.95, nesterov=1, weight_decay=1e-2)]
        init = self.init_scale * self.base.expand(1, 3, 5, 5)
        ours = train_batched("muon", rows, init, self.prompt, self.target, 1)
        reference = train_reference(lambda p: torch.optim.Muon(
            p, lr=1e-2, momentum=0.95, nesterov=True, weight_decay=1e-2), init[0],
            self.prompt, self.target, 1)
        torch.testing.assert_close(ours[0], reference, rtol=0, atol=2e-3)

    def test_newton_schulz_roughly_orthogonalizes(self):
        # Five quintic steps map singular values within ~100x of the largest
        # into roughly [0.7, 1.2]; much smaller ones are left partly unconverged
        # by design, as in the reference Muon.
        g = torch.Generator().manual_seed(3)
        u, _ = torch.linalg.qr(torch.randn(64, 5, 5, generator=g, dtype=torch.float64))
        v, _ = torch.linalg.qr(torch.randn(64, 5, 5, generator=g, dtype=torch.float64))
        s = 10 ** (-2 * torch.rand(64, 5, generator=g, dtype=torch.float64))
        singular = torch.linalg.svdvals(orthogonalize(u @ torch.diag_embed(s) @ v.transpose(1, 2)))
        self.assertTrue(bool(((singular > 0.6) & (singular < 1.25)).all()), singular)


def tiny_settings(**overrides) -> Settings:
    base = dict(train_prompts=64, batch_size=8, updates=30, eval_points=200,
                validation_prompts=32, test_prompts=32, train_eval_prompts=32,
                context_lengths=(4, 8, 31), context_prompts=32, seeds=(10,), epsilons=(0.1,),
                grid={"sgd": {"lr": (0.03,), "momentum": (0.0,), "weight_decay": (0.0,)}})
    base.update(overrides)
    return Settings(**base)


def load(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


class ReproducesNandan(unittest.TestCase):
    def test_sgd_reference_point_matches_train_one(self):
        """SGD lr .03, no momentum or decay is Nandan's study; curves must agree."""
        config = replace(Config.read(), initializations=(0.1,), seeds=(10,), train_prompts=64,
                         validation_prompts=32, batch_size=8, updates=30, evaluate_every=1,
                         checkpoint_every=10, fit_through_update=30, device="cpu", cpu_cores=1)
        settings = tiny_settings()
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get("ICL_ARTIFACT_ROOT")
            os.environ["ICL_ARTIFACT_ROOT"] = tmp
            try:
                folder = train_one(config, 10, 0.1)
            finally:
                if old is None:
                    os.environ.pop("ICL_ARTIFACT_ROOT", None)
                else:
                    os.environ["ICL_ARTIFACT_ROOT"] = old
            rows = json.loads((folder / "metrics.json").read_text())["rows"]
            result = load(runner.run_chunk(settings, chunks(settings)[0], Path(tmp) / "ours", log=lambda m: None))
        np.testing.assert_array_equal(result["steps"], [row["step"] for row in rows])
        for key in ("risk", "alpha"):
            np.testing.assert_allclose(result[f"metric_validation_{key}"][:, 0],
                                       [row[key] for row in rows], rtol=2e-5, atol=1e-7)


class Operational(unittest.TestCase):
    def test_resume_is_identical(self):
        settings = smoke_settings()
        chunk = next(c for c in chunks(settings) if c.optimizer == "muon")
        with tempfile.TemporaryDirectory() as tmp:
            whole = load(runner.run_chunk(settings, chunk, Path(tmp) / "a", log=lambda m: None))
            folder = Path(tmp) / "b"
            self.assertIsNone(runner.run_chunk(settings, chunk, folder, stop_after=97, log=lambda m: None))
            self.assertIsNone(runner.run_chunk(settings, chunk, folder, stop_after=101, log=lambda m: None))
            resumed = load(runner.run_chunk(settings, chunk, folder, log=lambda m: None))
            self.assertFalse((folder / f"{chunk.name}.partial.pt").exists())
        for key in whole:
            if key != "meta":
                np.testing.assert_array_equal(whole[key], resumed[key], err_msg=key)

    def test_divergence_is_isolated_and_frozen(self):
        stable = tiny_settings(updates=200, eval_points=50, epsilons=(0.1, 0.5),
                               grid={"sgd": {"lr": (0.03,), "momentum": (0.0,), "weight_decay": (0.0,)}})
        mixed = replace(stable, grid={"sgd": {"lr": (0.03, 50.0), "momentum": (0.0,), "weight_decay": (0.0,)}})
        with tempfile.TemporaryDirectory() as tmp:
            alone = load(runner.run_chunk(stable, chunks(stable)[0], Path(tmp) / "a", log=lambda m: None))
            both = load(runner.run_chunk(mixed, chunks(mixed)[0], Path(tmp) / "b", log=lambda m: None))
        bad = both["run_lr"] == 50.0
        self.assertTrue((both["diverged_step"][bad] > 0).all())
        self.assertTrue((both["diverged_step"][~bad] == -1).all())
        for i in np.flatnonzero(bad):
            after = both["steps"] >= both["diverged_step"][i]
            self.assertTrue(np.isnan(both["metric_validation_risk"][after, i]).all())
            self.assertTrue(np.isnan(both["params"][after, i]).all())
        np.testing.assert_allclose(both["metric_validation_risk"][:, ~bad],
                                   alone["metric_validation_risk"], rtol=1e-5)

    def test_smoke_sweep_runs_every_optimizer(self):
        settings = smoke_settings()
        with tempfile.TemporaryDirectory() as tmp:
            runner.run_all(Path(tmp), settings, device="cpu", only=None, checkpoint_seconds=1e9)
            report = runner.status(Path(tmp), settings)
            self.assertEqual(report["todo"] + report["partial"], [])
            files = sorted((Path(tmp) / report["sweep_id"] / "chunks").glob("*.npz"))
            optimizers = {str(load(f)["run_optimizer"][0]) for f in files}
        self.assertEqual(optimizers, {"sgd", "adam", "adamw", "muon"})


class Grid(unittest.TestCase):
    def test_full_grid_size(self):
        counts = {name: len(combinations(grid)) for name, grid in FULL_GRID.items()}
        self.assertEqual(counts, {"sgd": 84, "adam": 448, "adamw": 1792, "muon": 280})
        settings = Settings()
        total = sum(len(c.runs(settings)) for c in chunks(settings))
        self.assertEqual(total, 2604 * 5 * 3)
        self.assertTrue(all(len(c.combos) <= settings.combos_per_chunk for c in chunks(settings)))

    def test_no_duplicate_runs(self):
        settings = Settings()
        keys = [tuple(sorted((k, str(v)) for k, v in r.items() if k != "combo_index"))
                for c in chunks(settings) for r in c.runs(settings)]
        self.assertEqual(len(keys), len(set(keys)))

    def test_eval_schedule(self):
        steps = eval_steps(50_000, 400)
        self.assertEqual(steps[0], 0)
        self.assertEqual(steps[-1], 50_000)
        self.assertTrue((np.diff(steps) > 0).all())
        np.testing.assert_array_equal(steps[:21], np.arange(21))


if __name__ == "__main__":
    unittest.main()
