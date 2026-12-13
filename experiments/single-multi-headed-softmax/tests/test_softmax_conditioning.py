"""Checks for icl.softmax_conditioning, run before any experiment.

Runs with or without pytest:  PYTHONPATH=src python tests/test_softmax_conditioning.py
GPU checks (the reproduction of saved softmax-onset runs) are skipped without CUDA.
"""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))
from icl.softmax_conditioning import core, queue  # noqa: E402
from icl.softmax_onset import data as onset_data  # noqa: E402
from icl.softmax_onset.data import bayes_query, evaluate  # noqa: E402
from icl.softmax_onset.model import SoftmaxRegressor  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class Skipped(Exception):
    pass


def skip(reason):
    if "pytest" in sys.modules:
        sys.modules["pytest"].skip(reason)
    raise Skipped(reason)


class LeastSquares(torch.nn.Module):
    """Ideal in-context learner: x_q . pinv(X) y from the context.

    With `keep`, it ignores the covariance eigen-directions from `keep` on (coordinate axes, or
    the columns of `basis` for rotated inputs).
    """
    def __init__(self, d, keep=None, basis=None):
        super().__init__()
        self.d, self.keep, self.basis = d, keep, basis

    def forward(self, prompt):
        d = self.d
        x, y, xq = prompt[:, :-1, :d].detach(), prompt[:, :-1, d].detach(), prompt[:, -1, :d]
        if x.shape[1] == 0:
            return xq.sum(-1) * 0
        w_hat = (torch.linalg.pinv(x) @ y.unsqueeze(-1)).squeeze(-1)
        if self.keep is not None:
            q = torch.eye(d) if self.basis is None else self.basis
            coeff = w_hat @ q
            coeff = torch.cat((coeff[:, :self.keep], torch.zeros_like(coeff[:, self.keep:])), dim=1)
            w_hat = coeff @ q.T
        return (xq * w_hat).sum(-1)


class Zero(torch.nn.Module):
    def forward(self, prompt):
        return prompt[:, -1, 0] * 0


def test_kappa_one_reproduces_original_prompts():
    for device in DEVICES:
        for batch, n, d, seed in ((128, 31, 8, 10000123), (64, 40, 20, 5)):
            mine = core.prompts(batch, n, d, seed, device, 1.0)
            theirs = onset_data.prompts(batch, n, d, seed, device)
            assert all(torch.equal(a, b) for a, b in zip(mine, theirs)), f"kappa=1 differs on {device}"


def test_spectrum():
    for kappa in (1.0, 10.0, 100.0):
        lam = core.spectrum(20, kappa, "cpu").double()
        assert abs(lam.sum().item() - 20) < 1e-4, "trace must equal d"
        assert abs(lam.max().item() / lam.min().item() - kappa) / kappa < 1e-4, "condition number"
        assert torch.all(lam[:-1] >= lam[1:]), "largest eigenvalue first"


def test_covariance_labels_and_hidden_query():
    d, kappa = 20, 100.0
    z, target, w = core.prompts(4096, 9, d, 7, "cpu", kappa)
    x = z[..., :d].reshape(-1, d).double()
    cov = x.T @ x / x.shape[0]
    lam = core.spectrum(d, kappa, "cpu").double()
    assert torch.all((cov.diagonal() / lam - 1).abs() < 0.05), "empirical variances match the spectrum"
    off = cov - torch.diag(cov.diagonal())
    assert (off.abs() / torch.sqrt(lam[:, None] * lam[None, :])).max() < 0.05, "no correlations"
    labels = torch.einsum("bnd,bd->bn", z[..., :d], w)
    assert torch.allclose(z[:, :-1, d], labels[:, :-1], atol=1e-5), "context labels are w.x"
    assert torch.all(z[:, -1, d] == 0), "query label hidden"
    assert torch.allclose(target, labels[:, -1], atol=1e-5), "target is w.x_q"


def test_rotated_inputs_and_probe_in_eigenbasis():
    d, kappa = 20, 100.0
    q = core.rotation(d, "cpu")
    assert torch.allclose(q.T @ q, torch.eye(d), atol=1e-5), "rotation is orthogonal"
    assert (q - torch.eye(d)).abs().max() > 0.3, "rotation is not close to the identity"
    z, _, w = core.prompts(4096, 9, d, 7, "cpu", kappa, rotate=True)
    x = z[..., :d].reshape(-1, d).double()
    cov = x.T @ x / x.shape[0]
    expected = (q.double() * core.spectrum(d, kappa, "cpu").double()) @ q.double().T
    assert (cov - expected).abs().max() < 0.05 * expected.diagonal().max(), "covariance is Q diag(lambda) Q^T"
    unrotated, _, w_unrotated = core.prompts(4096, 9, d, 7, "cpu", kappa)
    assert torch.equal(w, w_unrotated), "same task weights"
    assert torch.allclose(z[..., :d], unrotated[..., :d] @ q.T, atol=1e-5), "same input draws, rotated"
    exact = core.per_direction(LeastSquares(d), kappa, "cpu", d, 40, rotate=True)
    half = core.per_direction(LeastSquares(d, keep=10, basis=q), kappa, "cpu", d, 40, rotate=True)
    axes = core.per_direction(LeastSquares(d, keep=10), kappa, "cpu", d, 40, rotate=True)
    assert max(exact) < 1e-3
    assert max(half[:10]) < 1e-3 and all(abs(e - 1) < 0.15 for e in half[10:]), "eigen-directions map to indices"
    expected = (q[10:] ** 2).sum(0)       # ignoring axes 10..19 leaves error sum_i>=10 Q_ij^2 along eigen-direction j
    assert max(abs(a - e) for a, e in zip(axes, expected.tolist())) < 0.1, "eigen-direction projection is right"


def test_bayes_target_with_anisotropic_inputs():
    for n in (40, 10):
        z, _, w = core.prompts(256, n, 20, 11, "cpu", 100.0)
        oracle = bayes_query(z, w).double()
        x, y, xq = z[:, :-1, :20].double(), z[:, :-1, 20].double(), z[:, -1, :20].double()
        min_norm = (xq * (torch.linalg.pinv(x) @ y.unsqueeze(-1)).squeeze(-1)).sum(-1)   # posterior mean
        assert torch.allclose(oracle, min_norm, rtol=1e-3, atol=1e-3), f"Bayes target wrong at N={n}"


def test_evaluate_scores_oracle_one_and_zero_predictor_zero():
    z, target, w = core.prompts(2048, 40, 20, 13, "cpu", 100.0)
    oracle = bayes_query(z, w)
    good = evaluate(LeastSquares(20), z, target, oracle)
    zero = evaluate(Zero(), z, target, oracle)
    assert good["learned_fraction"] > 0.999 and good["normalized_mse"] < 1e-3, good
    assert abs(zero["learned_fraction"]) < 1e-6, zero
    assert abs(zero["normalized_mse"] - 1) < 0.1, "trace normalization gives baseline ~1"


def test_per_direction_probe_recovers_known_answers():
    d, n = 20, 40
    exact = core.per_direction(LeastSquares(d), 100.0, "cpu", d, n)
    blind = core.per_direction(Zero(), 100.0, "cpu", d, n)
    half = core.per_direction(LeastSquares(d, keep=10), 100.0, "cpu", d, n)
    assert max(exact) < 1e-3, "perfect learner has zero error in every direction"
    assert all(abs(e - 1) < 0.15 for e in blind), "a model that ignores x_q has error ~1 everywhere"
    assert max(half[:10]) < 1e-3 and all(abs(e - 1) < 0.15 for e in half[10:]), "directions map to indices"


def test_direction_probe_leaves_training_untouched():
    """The in-training probe must not change parameters, their gradients or the optimizer state."""
    s = core.seeds(501, 20, 40)
    net = SoftmaxRegressor(20, 256, 8, 0.05, s["model_seed"])
    opt = core.make_optimizer(net, dict(optimizer="adam", lr=3e-4))
    z, y, w = core.prompts(128, 40, 20, 3, "cpu", 100.0)
    (.5 * (net(z) - y).square().mean() / 20).backward()
    opt.step()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    grads = [p.grad.clone() for p in net.parameters()]
    state = {k: v.clone() for k, v in opt.state[net.query.weight].items() if torch.is_tensor(v)}
    errors = core.direction_errors(net, z, w, 20)
    assert len(errors) == 20 and all(math.isfinite(e) for e in errors)
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items()), "parameters changed"
    assert all(torch.equal(g, p.grad) for g, p in zip(grads, net.parameters())), "parameter gradients changed"
    assert all(torch.equal(v, opt.state[net.query.weight][k]) for k, v in state.items()), "optimizer state changed"


def test_heldout_contexts_and_label_controls():
    folder = Path(tempfile.mkdtemp())
    try:
        out = core.heldout(LeastSquares(20), 100.0, "cpu", folder, 20, 40)
        assert set(out) == {"correct@0", *(f"bayes@{k}" for k in (0, 5, 10, 20, 40)),
                            *(f"{c}@{k}" for k in (5, 10, 20, 40) for c in ("correct", "zeroed", "shuffled"))}, sorted(out)
        for k in (0, 5, 10, 20, 40):        # the minimum-norm learner is the Bayes posterior mean at every k
            assert abs(out[f"correct@{k}"] - out[f"bayes@{k}"]) < 1e-3, (k, out[f"correct@{k}"], out[f"bayes@{k}"])
        assert out["bayes@40"] < 1e-4 and abs(out["bayes@5"] - 0.51) < 0.05, "kappa=100 Bayes floor"
        assert out["correct@40"] < 1e-3, "full context: perfect learner is exact"
        assert abs(out["correct@0"] - 1) < 0.1, "no context: zero prediction, baseline error"
        assert abs(out["zeroed@40"] - 1) < 0.1, "zeroed labels: learner predicts zero"
        assert out["shuffled@40"] > 1.1, "shuffled labels hurt"
        assert out["correct@5"] > out["correct@10"] > out["correct@20"] > out["correct@40"], "more context helps"
        saved = torch.load(folder / "heldout_errors.pt")
        assert sorted(saved) == [0, 5, 10, 20, 40] and saved[40].shape == (2048,)
    finally:
        shutil.rmtree(folder)


def test_pairing_and_optimizer_settings():
    s = core.seeds(501, 20, 40)
    a = SoftmaxRegressor(20, 256, 8, 0.05, s["model_seed"])
    b = SoftmaxRegressor(20, 256, 8, 0.05, s["model_seed"])
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())), "same init"
    sgd = core.make_optimizer(a, dict(optimizer="sgd", lr=0.01))
    assert sgd.param_groups[0]["momentum"] == 0.9 and sgd.param_groups[0]["lr"] == 0.01
    adam = core.make_optimizer(a, dict(optimizer="adam", lr=3e-4))
    assert adam.param_groups[0]["betas"] == (0.9, 0.999) and adam.param_groups[0]["weight_decay"] == 0
    muon = core.make_optimizer(a, dict(optimizer="muon", lr=0.01))
    hidden = {id(p) for g in muon.param_groups if g["use_muon"] for p in g["params"]}
    aux = [g for g in muon.param_groups if not g["use_muon"]]
    assert hidden == {id(a.query.weight), id(a.key.weight), id(a.value.weight), id(a.output.weight)}
    assert {id(p) for p in aux[0]["params"]} == {id(a.read_in.weight), id(a.read_out.weight)}
    assert aux[0]["lr"] == 0.001 and [g["lr"] for g in muon.param_groups if g["use_muon"]] == [0.01]
    assert len(list(a.parameters())) == 6, "every parameter is in exactly one group"


def test_queue_selection_boundary_and_confirmation():
    root = Path(tempfile.mkdtemp())
    original = queue.ROOT
    queue.ROOT = root
    (root / "outcomes").mkdir()
    try:
        def put(j, validation=None, status="completed"):
            record = dict(id=j["id"], status=status, steps=queue.planned_steps())
            if validation is not None:
                record["validation"] = validation
            queue.write_json(root / "outcomes" / f"{j['id']}.json", record)
        grid = queue.PLAN["learning_rates"]["adam"]
        sweep = [queue.job(100, False, "adam", lr, 501, "sweep") for lr in grid]
        assert queue.block(100, False, "adam")[1] is None, "incomplete block selects nothing"
        for j, v in zip(sweep, (0.5, 0.2, 0.2, 0.3, 0.9)):            # tie between 3e-4 and 1e-3
            put(j, v)
        jobs, best, issue = queue.block(100, False, "adam")
        assert best["lr"] == 0.0003 and len(jobs) == 5 and issue is None, "interior winner, tie to the lower rate"
        confirm = [j for j in queue.jobs() if j["stage"] == "confirm" and j["kappa"] == 100 and not j["rotate"]
                   and j["optimizer"] == "adam"]
        assert [j["seed"] for j in confirm] == [601, 602, 603] and all(j["lr"] == 0.0003 for j in confirm)
        assert queue.job(100, True, "adam", 3e-4, 501, "sweep")["id"] != sweep[1]["id"], "rotated jobs are distinct"
        muon = [queue.job(1, False, "muon", lr, 501, "sweep") for lr in queue.PLAN["learning_rates"]["muon"]]
        put(muon[0], 0.1)
        put(muon[1], 0.4)
        put(muon[2], status="diverged")
        put(muon[3], 0.6)
        put(muon[4], 0.7)
        jobs, best, _ = queue.block(1, False, "muon")
        assert best is None and jobs[-1]["stage"] == "boundary" and jobs[-1]["lr"] == 0.001, "edge winner extends"
        put(jobs[-1], 0.05)
        jobs, best, _ = queue.block(1, False, "muon")
        assert best["lr"] == 0.001, "boundary rate can win"
        short = queue.job(10, False, "sgd", 0.01, 501, "sweep")
        put(short, 0.01)
        record = json.loads((root / "outcomes" / f"{short['id']}.json").read_text())
        queue.write_json(root / "outcomes" / f"{short['id']}.json", dict(record, steps=300))
        assert not queue.usable(queue.outcome(short["id"])), "a shorter run never counts as a result"
        assert queue.outward(0.3, True) == 1.0 and abs(queue.outward(1e-4, False) - 3e-5) < 1e-12
        assert abs(queue.outward(0.003, False) - 0.001) < 1e-12 and abs(queue.outward(0.01, True) - 0.03) < 1e-12
    finally:
        queue.ROOT = original
        shutil.rmtree(root)


def test_claims_recover_from_dead_and_silent_attempts():
    root = Path(tempfile.mkdtemp())
    original = queue.ROOT
    queue.ROOT = root
    for sub_folder in ("outcomes", "claims", "runs"):
        (root / sub_folder).mkdir()
    messages = []
    log = messages.append
    try:
        key = "k100-adam-lr0.001-s501"
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        first = queue.claim(key)
        queue.write_json(first, dict(host=queue.HOST, pid=dead.pid, started=time.time()))
        assert queue.claim(key) is None, "an open attempt blocks a second claim"
        assert queue.reconcile(log) == [], "dead process is not live"
        assert queue.failures(key) == 1 and queue.claim(key).name.endswith(".try2"), "dead attempt is retried"
        live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "softmax_conditioning.queue", key])
        try:
            queue.write_json(root / "claims" / f"{key}.try2", dict(host=queue.HOST, pid=live.pid, started=time.time()))
            assert queue.reconcile(log) == [key], "a live trial on this host is counted"
        finally:
            live.kill()
            live.wait()
        other = "k1-muon-lr0.01-s501"
        path = queue.claim(other)
        queue.write_json(path, dict(host="elsewhere", pid=12345, started=time.time()))
        assert queue.reconcile(log) == [] and queue.failures(other) == 0, "fresh claim from another host stays open"
        old = time.time() - queue.STALE_SECONDS - 60
        os.utime(path, (old, old))
        queue.reconcile(log)
        assert queue.failures(other) == 1, "silent claim from another host fails"
        for attempt in (2, 3):
            path = queue.claim(other)
            assert path.name.endswith(f".try{attempt}")
            queue.fail(other, path, "test", log)
        assert queue.outcome(other)["status"] == "infrastructure_failure"
        assert queue.claim(other) is None or queue.outcome(other) is not None
        muon = [queue.job(1, False, "muon", lr, 501, "sweep") for lr in queue.PLAN["learning_rates"]["muon"]]
        for j in muon:
            if j["id"] != other:
                queue.write_json(root / "outcomes" / f"{j['id']}.json",
                                 dict(id=j["id"], status="completed", validation=0.5, steps=queue.planned_steps()))
        _, best, issue = queue.block(1, False, "muon")
        assert best is None and issue.startswith("infrastructure"), "a crashed rate blocks selection"
        assert any(other in p for p in queue.problems())
    finally:
        queue.ROOT = original
        shutil.rmtree(root)


def test_safety_checks_refuse_mixed_or_shortened_runs():
    original_root, original_steps = queue.ROOT, os.environ.get("ICL_COND_STEPS")
    root = Path(tempfile.mkdtemp())
    try:
        os.environ["ICL_COND_STEPS"] = "300"
        queue.ROOT = queue.DEFAULT_ROOT
        try:
            queue.check_environment()
            raise AssertionError("smoke-test steps accepted for the real results folder")
        except SystemExit:
            pass
        queue.ROOT = root
        queue.check_environment()
        (root / "outcomes").mkdir()
        queue.write_json(root / "outcomes" / "x.json", dict(id="x", status="completed", source="another version"))
        try:
            queue.check_outcomes()
            raise AssertionError("outcomes from another code version accepted")
        except SystemExit:
            pass
    finally:
        queue.ROOT = original_root
        if original_steps is None:
            os.environ.pop("ICL_COND_STEPS", None)
        else:
            os.environ["ICL_COND_STEPS"] = original_steps
        shutil.rmtree(root)


def test_optimizer_overrides_and_defaults():
    from icl.softmax_onset.train import optimizer_for
    net = SoftmaxRegressor(20, 256, 8, 0.05, 300501)
    plain = core.make_optimizer(net, dict(optimizer="adam", lr=1e-3))
    reference = optimizer_for(net, dict(name="adam", lr=1e-3, aux_lr=0.001))
    assert plain.param_groups[0]["betas"] == reference.param_groups[0]["betas"] == (0.9, 0.999), "defaults unchanged"
    tuned = core.make_optimizer(net, dict(optimizer="adam", lr=1e-3, beta1=0.95, beta2=0.99))
    assert all(g["betas"] == (0.95, 0.99) for g in tuned.param_groups)
    muon = core.make_optimizer(net, dict(optimizer="muon", lr=0.03, momentum=0.9, aux_lr=1e-4))
    hidden = [g for g in muon.param_groups if g["use_muon"]]
    aux = [g for g in muon.param_groups if not g["use_muon"]]
    assert [g["momentum"] for g in hidden] == [0.9] and [g["lr"] for g in hidden] == [0.03]
    assert [g["lr"] for g in aux] == [1e-4] and aux[0]["betas"] == (0.9, 0.95), "auxiliary Adam keeps its betas"
    default_muon = core.make_optimizer(net, dict(optimizer="muon", lr=0.03))
    assert [g["momentum"] for g in default_muon.param_groups if g["use_muon"]] == [0.95]
    assert [g["lr"] for g in default_muon.param_groups if not g["use_muon"]] == [0.001]
    assert core.make_optimizer(net, dict(optimizer="sgd", lr=0.01, momentum=0.0)).param_groups[0]["momentum"] == 0.0


def test_fine_evaluation_schedule():
    folder = Path(tempfile.mkdtemp())
    os.environ["ICL_COND_STEPS"] = "60"
    try:
        core.train(dict(id="sched", kappa=100.0, optimizer="adam", lr=1e-3, seed=7, fine_until=40, fine_every=10),
                   folder, device="cpu")
        steps = [json.loads(line)["step"] for line in (folder / "metrics.jsonl").open()]
        assert steps == [0, 10, 20, 30, 40, 60], steps
    finally:
        os.environ.pop("ICL_COND_STEPS", None)
        shutil.rmtree(folder)


def test_grid_jobs_selection_and_confirmations():
    original_q = queue.ROOT                # importing grid points queue at the grid folder; restore it afterwards
    from icl.softmax_conditioning import grid
    root = Path(tempfile.mkdtemp())
    original_g = grid.ROOT
    queue.ROOT = grid.ROOT = root
    for sub_folder in ("outcomes", "claims", "runs"):
        (root / sub_folder).mkdir()
    try:
        listed = grid.jobs()
        assert len(listed) == 216 and len({j["id"] for j in listed}) == 216, "216 distinct tuning jobs (3 conditions)"
        assert grid.job(100, False, "adam", dict(lr=1e-3, beta1=0.9, beta2=0.99), 501, "tune")["id"] == \
            "k100-adam-lr0.001-b1_0.9-b2_0.99-s501"
        block = grid.tuning(100, False, "adam")
        assert grid.winners(100, False, "adam") == (None, None), "incomplete grid selects nothing"

        def put(j, validation, curve, status="completed"):
            queue.write_json(root / "outcomes" / f"{j['id']}.json",
                             dict(id=j["id"], status=status, validation=validation, steps=queue.planned_steps()))
            (root / "runs" / j["id"]).mkdir(parents=True, exist_ok=True)
            with (root / "runs" / j["id"] / "metrics.jsonl").open("w") as out:
                for step, value in curve:
                    out.write(json.dumps(dict(step=step, learned_fraction=value)) + "\n")
        for i, j in enumerate(block):
            put(j, 0.5 + 0.01 * i, [(0, 0.0), (1000, 0.2), (2000, 0.3)])
        fastest, precise = block[7], block[12]
        put(fastest, 0.6, [(0, 0.0), (1000, 0.8), (2000, 0.9)])
        put(precise, 0.2, [(0, 0.0), (1000, 0.1), (2000, 0.2)])
        put(block[3], 0.1, [(0, 0.0), (2000, 0.95)], status="diverged")
        chosen, issue = grid.winners(100, False, "adam")
        assert issue is None and chosen["fast"]["id"] == fastest["id"] and chosen["accurate"]["id"] == precise["id"]
        assert abs(grid.fast_score(fastest["id"]) - (0.7 * (0.4 + 0.85) / 2 + 0.3 * 0.9)) < 1e-12
        conf = grid.confirmations(100, False, "adam")
        assert len(conf) == 10 and {c["seed"] for c in conf} == {601, 602, 603, 604, 605}
        assert all(c["fine_until"] == 2000 for c in conf), "confirmations keep the fine schedule"
        put(precise, 0.6, [(0, 0.0), (1000, 0.8), (2000, 0.9)])          # tie on speed: lower rate wins, one winner
        chosen, _ = grid.winners(100, False, "adam")
        winner = min((fastest, precise), key=lambda j: (j["lr"], block.index(j)))
        assert chosen["fast"]["id"] == winner["id"]
        original_allowed = grid.ALLOWED
        grid.ALLOWED = {"k1", "k100r"}
        try:
            assert all(grid.allowed(j) == (queue.tag(j["kappa"], j["rotate"]) in ("k1", "k100r")) for j in grid.jobs())
            assert sum(grid.allowed(j) for j in grid.tuning(1, False, "adam")) == 30
            assert not any(grid.allowed(j) for j in grid.tuning(100, False, "muon")), "pinned conditions are excluded"
        finally:
            grid.ALLOWED = original_allowed
        put(block[0], None, [(0, 0.0)], status="infrastructure_failure")
        assert grid.winners(100, False, "adam")[0] is None and any("infrastructure" in x for x in grid.problems())
        os.environ["ICL_COND_STEPS"] = "300"
        grid.ROOT = grid.DEFAULT_ROOT
        try:
            grid.check_environment()
            raise AssertionError("smoke-test steps accepted for the real grid folder")
        except SystemExit:
            pass
    finally:
        os.environ.pop("ICL_COND_STEPS", None)
        queue.ROOT, grid.ROOT = original_q, original_g
        shutil.rmtree(root)


def test_loss_log_checkpoints_and_replay():
    """Loss logging and checkpoints leave training unchanged; a replay matches the logged rows exactly."""
    from icl.softmax_conditioning import replay
    os.environ["ICL_COND_STEPS"] = "60"
    plain, logged = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    try:
        base = dict(id="t", kappa=1.0, optimizer="muon", lr=0.03, momentum=0.9, aux_lr=1e-4, seed=3, d=6, N=12,
                    fine_until=60, fine_every=10)
        core.train(base, plain, device="cpu")
        job = dict(base, loss_log=True, checkpoint_every=20, heldout_contexts=[0, 5, 12])
        record = core.train(job, logged, device="cpu")

        def rows(folder):
            return [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in (folder / "metrics.jsonl").open()]
        assert rows(plain) == rows(logged), "loss logging and checkpoints must not change training"
        assert [r["step"] for r in rows(logged)] == list(range(0, 61, 10))
        losses = np.load(logged / "train_loss.npy")
        assert losses.shape == (60,) and np.isfinite(losses).all()
        assert sorted(p.name for p in (logged / "checkpoints").iterdir()) == ["step000000.pt", "step000020.pt", "step000040.pt"]
        assert {"bayes@12", "correct@12", "zeroed@12", "shuffled@12"} <= set(record["heldout"]) and "correct@20" not in record["heldout"]
        run = core.setup(job, "cpu")                                   # logged loss 0 = initial network on minibatch 0
        z, y, _ = core.prompts(core.PLAN["batch_size"], 12, 6, run.seeds["data_seed"], "cpu", 1.0)
        assert abs(float((.5 * (run.network(z) - y).square().mean() / 6).detach()) - float(losses[0])) < 1e-6
        (logged / "job.json").write_text(json.dumps(job))
        replayed, worst = replay.replay(logged, 25, 45, 1, device="cpu")   # resumes from the update-20 checkpoint
        assert [r["step"] for r in replayed] == list(range(25, 46)), "a row at every update"
        assert worst == 0.0, f"replay differs from the logged rows by {worst}"
        (logged / "checkpoints" / "step000000.pt").unlink()
        replayed, worst = replay.replay(logged, 0, 12, 1, device="cpu")    # nothing at or before 0: from the start
        assert worst == 0.0 and replayed[0]["step"] == 0 and len(replayed) == 13
    finally:
        os.environ.pop("ICL_COND_STEPS", None)
        shutil.rmtree(plain)
        shutil.rmtree(logged)


def test_scaling_jobs():
    original_q = queue.ROOT                # importing scaling points queue at its folder; restore it afterwards
    from icl.softmax_conditioning import scaling
    try:
        plan, listed = scaling.PLAN, scaling.jobs()
        assert len(listed) == len(plan["axes"]) * 3 * len(plan["seeds"]) == 117
        assert len({j["id"] for j in listed}) == len(listed)
        assert {(j["d"], j["N"]) for j in listed} == {tuple(a) for a in plan["axes"]}
        assert {j["seed"] for j in listed} == {10, 11, 12}, "Nandan's seeds"
        for j in listed:
            assert j["kappa"] == 1.0 and not j["rotate"] and j["fine_until"] == 12000 and j["fine_every"] == 10
            assert j["loss_log"] and j["checkpoint_every"] == 1000
            assert max(j["heldout_contexts"]) == j["N"] and min(j["heldout_contexts"]) == 0
        assert scaling.job(8, 3, "sgd", 10)["heldout_contexts"] == [0, 3]
        assert scaling.job(8, 127, "sgd", 10)["heldout_contexts"] == [0, 5, 10, 20, 40, 127]
        assert (listed[0]["d"], listed[0]["N"]) == (128, 31), "largest prompts first"
        adam = next(j for j in listed if j["optimizer"] == "adam")
        groups = core.make_optimizer(SoftmaxRegressor(8, 256, 8, 0.05, 1), adam).param_groups
        assert all(g["lr"] == 0.0003 and tuple(g["betas"]) == (0.9, 0.999) for g in groups), "Adam exactly as Nandan ran it"
        muon = next(j for j in listed if j["optimizer"] == "muon")
        groups = core.make_optimizer(SoftmaxRegressor(8, 256, 8, 0.05, 1), muon).param_groups
        assert {(g["use_muon"], g["lr"]) for g in groups} == {(True, 0.03), (False, 0.0001)}
        assert all(g["momentum"] == 0.9 for g in groups if g["use_muon"])
    finally:
        queue.ROOT = original_q


def test_followup_level_and_relative_onset():
    original_q = queue.ROOT                # importing scaling points queue at its folder; restore it afterwards
    from icl.softmax_conditioning import scaling_followup as F
    try:
        steps = 12000
        rise = lambda s, top, at: top / (1 + math.exp(-(s - at) / 20))
        rows = [dict(step=s, learned_fraction=rise(s, 0.4, 300)) for s in range(0, steps + 1, 10)]
        lvl = F.level(rows, steps)
        assert abs(lvl - 0.4) < 1e-9
        assert F.relative_onset(rows, lvl) == 300, "half the level is reached at the midpoint of the rise"
        assert F.relative_onset(rows, lvl) == F.A.onset(rows, threshold=0.2)
        flat = [dict(step=s, learned_fraction=0.001 * (-1) ** (s // 10)) for s in range(0, steps + 1, 10)]
        assert F.level(flat, steps) < F.LEARNED and F.relative_onset(flat, F.level(flat, steps)) is None, "never learned"
        assert F.level(rows[:600], steps) is None, "a run that stopped early has no level"
        decay = [dict(step=s, learned_fraction=rise(s, 0.2, 300) - (0.1 if s > 2000 else 0.0))
                 for s in range(0, steps + 1, 10)]
        assert abs(F.level(decay, steps) - 0.1) < 1e-9, "the level is where the run ends, not its peak"
        assert F.relative_onset(decay, F.level(decay, steps)) == 280
        assert F.relative_onset(rows[:30] + [dict(step=300, nonfinite=True)] + rows[31:], lvl) == 310, \
            "an evaluation without a learned fraction is skipped"
    finally:
        queue.ROOT = original_q


def _saved_run(name, lr, d, n, seed):
    for folder in (STUDY / "results/runs").iterdir():
        c = json.loads((folder / "training.json").read_text())["config"]
        if (c["d"], c["N"], c["optimizer"]["name"], c["optimizer"]["lr"], c["model_seed"]) == (d, n, name, lr, 300000 + seed):
            return [json.loads(line) for line in (folder / "metrics.jsonl").open()]
    raise FileNotFoundError((name, lr, d, n, seed))


def test_reproduces_saved_softmax_onset_runs(steps=600):
    """kappa=1 with the softmax-onset settings must retrace Nandan's saved trajectories."""
    if not torch.cuda.is_available():
        skip("needs CUDA, like the saved runs")
    os.environ["ICL_COND_STEPS"] = str(steps)
    try:
        for name, lr, extra in (("adam", 0.0003, {}), ("muon", 0.01, {}), ("sgd", 0.3, dict(momentum=0.0))):
            folder = Path(tempfile.mkdtemp())
            try:
                job = dict(id="repro", kappa=1.0, optimizer=name, lr=lr, seed=10, d=8, N=31, **extra)
                core.train(job, folder)
                mine = {r["step"]: r for r in map(json.loads, (folder / "metrics.jsonl").open())}
                theirs = {r["step"]: r for r in _saved_run(name, lr, 8, 31, 10) if r["step"] <= steps}
                diff = {s: max(abs(mine[s][k] - theirs[s][k]) for k in ("normalized_mse", "learned_fraction"))
                        for s in sorted(theirs)}
                assert all(len(mine[s]["direction_error"]) == 8 for s in mine), "direction probe logged at every evaluation"
                print(f"  {name}: difference at update 0 {diff[0]:.1e}, at 100 {diff[100]:.1e}, "
                      f"largest over 0-{steps} {max(diff.values()):.1e}")
                assert diff[0] < 1e-5, (f"{name}: differs at update 0 - initial model, data or evaluation differ, "
                                        "or this GPU model draws CUDA random numbers differently from the saved runs' A100")
                assert max(diff.values()) < 1e-3, f"{name}: training does not retrace the saved run"
            finally:
                shutil.rmtree(folder)
    finally:
        os.environ.pop("ICL_COND_STEPS", None)


if __name__ == "__main__":
    failures = 0
    for name, test in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]:
        try:
            test()
            print(f"PASS {name}")
        except Skipped as reason:
            print(f"SKIP {name}: {reason}")
        except Exception as error:  # report every failure, not just the first
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
    print(f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
