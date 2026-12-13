"""Tests for the batch-size grid (icl.softmax_conditioning.batchgrid and batchtrain).

  PYTHONPATH=src python tests/test_batch_grid.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

from icl.softmax_conditioning import batchgrid as G
from icl.softmax_conditioning import batchtrain as T
from icl.softmax_conditioning import core
from icl.softmax_conditioning import queue


class Scratch:
    """Point the queue and the grid at an empty results folder for one test."""

    def __enter__(self):
        self.saved = (queue.ROOT, G.ROOT, G.BLOCKS)
        G.BLOCKS = None                      # every block, whichever host runs the tests
        self.root = Path(tempfile.mkdtemp())
        for sub in ("outcomes", "claims", "runs"):
            (self.root / sub).mkdir()
        queue.ROOT = G.ROOT = self.root
        G.clear_cache()
        return self.root

    def __exit__(self, *exc):
        queue.ROOT, G.ROOT, G.BLOCKS = self.saved
        G.clear_cache()
        shutil.rmtree(self.root)


def put(root, j, curve, status="completed", steps=None):
    """Fake outcome and metrics for job j; curve: list of (examples, learned_fraction)."""
    queue.write_json(root / "outcomes" / f"{j['id']}.json",
                     dict(id=j["id"], status=status, steps=j["steps"] if steps is None else steps, source="test"))
    (root / "runs" / j["id"]).mkdir(parents=True, exist_ok=True)
    with (root / "runs" / j["id"] / "metrics.jsonl").open("w") as out:
        for examples, lf in curve:
            out.write(json.dumps(dict(examples=examples, step=examples // j["batch_size"], learned_fraction=lf)) + "\n")


def flat(level, window=None):
    window = window or G.PLAN["score_examples"]
    return [(e, level) for e in range(0, window + 1, 1024)]


def test_every_batch_size_is_evaluated_at_the_same_prompt_counts():
    tr = G.PLAN["training"]
    for plan in (tr["eval"], tr["scaling_eval"]):
        seen = None
        for b in G.PLAN["batch_sizes"]:
            steps = tr["examples"] // b
            assert steps * b == tr["examples"], b
            points = {s * b for s in T.schedule(b, steps, plan)}
            assert 0 in points and tr["examples"] in points
            assert set(range(0, plan["fine_until"] + 1, plan["fine_every"])) <= points
            seen = points if seen is None else seen
            assert points == seen, f"batch {b} is evaluated at different prompt counts"
    assert G.PLAN["score_examples"] in seen


def test_grid_jobs():
    for k in G.PLAN["conditions"]:
        counts = {opt: len(G.tuning(k, opt)) for opt in G.OPTIMIZERS}
        assert counts == {"muon": 150, "adam": 150, "sgd": 60}, counts
    every = [j for k in G.PLAN["conditions"] for opt in G.OPTIMIZERS for j in G.tuning(k, opt)]
    assert len(every) == 1080 and len({j["id"] for j in every}) == 1080
    j = G.job(10, "adam", dict(lr=1e-3, beta1=0.9, beta2=0.99, batch_size=64), 501, "tune")
    assert j["id"] == "k10-adam-lr0.001-b1_0.9-b2_0.99-B64-s501", j["id"]
    assert j["steps"] == 24000 and not j["probe"] and not j["final_tests"] and not j["loss_log"]
    c = G.job(10, "adam", G.setting_of(j), 601, "confirm")
    assert c["probe"] and c["final_tests"] and c["loss_log"] and c["eval"] == G.PLAN["training"]["eval"]


def test_reproduces_core_train_at_batch_128():
    """With core's data-seed formula and batch 128, batchtrain is the same computation as core.train."""
    os.environ["ICL_COND_STEPS"] = "24"
    try:
        for opt, extra in (("adam", dict(lr=1e-3, beta1=0.9, beta2=0.99)), ("muon", dict(lr=0.03, momentum=0.9, aux_lr=1e-4)),
                           ("sgd", dict(lr=0.03, momentum=0.9))):
            a, b = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
            try:
                base = dict(id="repro", kappa=10.0, rotate=False, optimizer=opt, seed=7, d=8, N=15, **extra)
                core.train(dict(base, fine_until=24, fine_every=8), a, device="cpu")
                T.train(dict(base, batch_size=128, steps=24, data_stride=core.PLAN["steps"], probe=True, source="t",
                             eval=dict(fine_every=1024, fine_until=24 * 128, every=24 * 128)), b, device="cpu")
                old = {r["step"]: r for r in map(json.loads, (a / "metrics.jsonl").open())}
                new = {r["step"]: r for r in map(json.loads, (b / "metrics.jsonl").open())}
                assert sorted(new) == [0, 8, 16, 24] and set(new) <= set(old), (sorted(old), sorted(new))
                for s in new:
                    for key in ("learned_fraction", "normalized_mse", "direction_error"):
                        assert new[s][key] == old[s][key], (opt, s, key, new[s][key], old[s][key])
                    assert new[s]["examples"] == s * 128
            finally:
                shutil.rmtree(a)
                shutil.rmtree(b)
    finally:
        os.environ.pop("ICL_COND_STEPS", None)


def test_batch_size_sets_the_minibatch_and_the_number_of_updates():
    calls, original = [], core.prompts

    def spy(batch, *args, **kwargs):
        calls.append(batch)
        return original(batch, *args, **kwargs)

    core.prompts = spy
    try:
        rows = {}
        for batch in (32, 64):
            folder = Path(tempfile.mkdtemp())
            try:
                calls.clear()
                job = dict(id="b", kappa=1.0, rotate=False, optimizer="adam", lr=1e-3, seed=3, d=8, N=15,
                           batch_size=batch, steps=4096 // batch, data_stride=100000, probe=False, source="t",
                           eval=dict(fine_every=1024, fine_until=4096, every=4096))
                record = T.train(job, folder, device="cpu")
                assert record["steps"] == 4096 // batch and record["examples"] == 4096
                assert calls.count(batch) == 4096 // batch, (batch, calls.count(batch))
                rows[batch] = [json.loads(line) for line in (folder / "metrics.jsonl").open()]
            finally:
                shutil.rmtree(folder)
        assert [r["examples"] for r in rows[32]] == [r["examples"] for r in rows[64]] == [0, 1024, 2048, 3072, 4096]
        assert [r["step"] for r in rows[32]] == [0, 32, 64, 96, 128]
        assert [r["step"] for r in rows[64]] == [0, 16, 32, 48, 64]
    finally:
        core.prompts = original


def test_seeds_never_share_training_prompts():
    stride, most = G.PLAN["training"]["data_stride"], G.PLAN["training"]["examples"] // min(G.PLAN["batch_sizes"])
    seeds = sorted({G.PLAN["tune_seed"], *G.PLAN["confirm_seeds"], *G.PLAN["scaling"]["seeds"]})
    spans = sorted((T.data_seed(s, stride), T.data_seed(s, stride) + most) for s in seeds)
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:])), spans
    largest_other = max(900000 + s * 10000 + 128 * 100 + 127 for s in seeds)       # validation seeds
    assert largest_other < spans[0][0] and core.PLAN["heldout"]["seed"] < spans[0][0]


def test_score():
    w = G.PLAN["score_examples"]
    rows = [dict(examples=e, learned_fraction=e / w) for e in range(0, w + 1, 1024)]
    assert abs(G.score(rows) - 0.5) < 1e-12
    assert G.score(rows[:-1]) is None, "a run that did not reach the window has no score"
    assert abs(G.score(rows + [dict(examples=w + 12800, learned_fraction=5.0)]) - 0.5) < 1e-12


def test_selection_confirmation_and_sweeps():
    with Scratch() as root:
        grid = G.tuning(1, "adam")
        assert G.winner(1, "adam") == (None, None), "incomplete grid selects nothing"
        for j in grid:
            put(root, j, flat(0.3))
        best = next(j for j in grid if (j["lr"], j["beta1"], j["beta2"], j["batch_size"]) == (1e-3, 0.95, 0.99, 64))
        put(root, best, flat(0.6))
        diverged = next(j for j in grid if j["lr"] == 3e-3 and j["batch_size"] == 512)
        put(root, diverged, flat(0.9), status="diverged")
        short = next(j for j in grid if j["lr"] == 2e-3 and j["batch_size"] == 256)
        put(root, short, flat(0.95), steps=short["steps"] - 1)
        G.clear_cache()
        chosen, issue = G.winner(1, "adam")
        assert issue is None and chosen["id"] == best["id"], chosen["id"]
        conf = G.confirmations(1, "adam")
        assert [c["seed"] for c in conf] == G.PLAN["confirm_seeds"]
        assert all(G.setting_of(c) == G.setting_of(best) and c["stage"] == "confirm" for c in conf)
        tie = next(j for j in grid if (j["lr"], j["batch_size"]) == (3e-4, 128))
        put(root, tie, flat(0.6))
        G.clear_cache()
        assert G.winner(1, "adam")[0]["id"] == tie["id"], "ties go to the lower learning rate"
        assert G.scaling_jobs() == [], "sweeps wait for all three kappa = 1 selections"
        for opt in ("muon", "sgd"):
            for j in G.tuning(1, opt):
                put(root, j, flat(0.2 if j["batch_size"] != 32 else 0.4))
        G.clear_cache()
        sweep = G.scaling_jobs()
        assert len(sweep) == 13 * 3 * 3 and len({j["id"] for j in sweep}) == len(sweep)
        for j in sweep:
            w = G.winner(1, j["optimizer"])[0]
            assert G.setting_of(j) == G.setting_of(w) and j["eval"] == G.PLAN["training"]["scaling_eval"]
            assert j["N"] in j["heldout_contexts"] and max(j["heldout_contexts"]) <= j["N"]
        assert all(j["batch_size"] == 32 for j in sweep if j["optimizer"] != "adam")
        listed = G.jobs()
        stages = [j["stage"] for j in listed]
        assert stages[:9] == ["confirm"] * 9 and stages[9:9 + len(sweep)] == ["scaling"] * len(sweep)
        tune = [j for j in listed if j["stage"] == "tune"]
        assert tune[0]["kappa"] == 1 and tune[0]["optimizer"] == "muon" and tune[0]["batch_size"] == 32
        assert [j["kappa"] for j in tune] == sorted(j["kappa"] for j in tune), "kappa = 1 first"
        put(root, grid[0], [], status="infrastructure_failure")
        G.clear_cache()
        assert G.winner(1, "adam")[0] is None and any("infrastructure" in p for p in G.problems())


def test_trial_refuses_other_code_and_smoke_plans_need_their_own_root():
    with Scratch() as root:
        j = G.tuning(100, "sgd")[0]
        (root / "runs" / j["id"]).mkdir(parents=True)
        queue.write_json(root / "runs" / j["id"] / "job.json", dict(j, source="not-this-code"))
        try:
            G.run_trial(j["id"])
            raise AssertionError("trial ran with another code version")
        except SystemExit as e:
            assert e.code == G.EXIT_ATTENTION, e.code
    assert T.identity(G.PLAN["training"]) != T.identity(dict(G.PLAN["training"], examples=1))
    saved = (G.PLAN_PATH, G.ROOT)
    try:
        G.PLAN_PATH, G.ROOT = Path("/tmp/some-smoke-plan.json"), G.REAL_ROOT
        try:
            G.check_environment()
            raise AssertionError("smoke plan accepted for the real results folder")
        except SystemExit as e:
            assert e.code == G.EXIT_ATTENTION
        G.ROOT = Path("/tmp/some-smoke-root")
        G.check_environment()                    # a smoke plan with its own folder is fine
    finally:
        G.PLAN_PATH, G.ROOT = saved


def test_claims_skip_temporaries_and_heartbeat_tolerates_missing_files():
    with Scratch() as root:
        j = G.tuning(1, "sgd")[0]
        real = queue.claim(j["id"])
        queue.write_json(real, dict(host="elsewhere", pid=1, started=0))
        (root / "claims" / f".{j['id']}.try2.12345.tmp").write_text("{}")       # another host mid-write
        assert [k for k, _, _ in queue.open_claims()] == [j["id"]]
        assert queue.heartbeat(j["id"], real) > 0
        assert queue.heartbeat("no-such-job", root / "claims" / "no-such-job.try1") == 0.0


def test_failed_confirmations_and_sweeps_are_reported():
    with Scratch() as root:
        for opt in G.OPTIMIZERS:
            for j in G.tuning(1, opt):
                put(root, j, flat(0.3))
        G.clear_cache()
        conf = G.confirmations(1, "adam")[0]
        sweep = G.scaling_jobs()[0]
        put(root, conf, [], status="infrastructure_failure")
        put(root, sweep, flat(0.2), status="diverged")
        G.clear_cache()
        issues = G.problems()
        assert any(conf["id"] in i for i in issues) and any(sweep["id"] in i for i in issues), issues


def test_hosts_must_share_code_and_plan_and_scores_of_unreadable_runs_are_not_cached():
    with Scratch() as root:
        G.check_fingerprint("abc")                       # first host records
        G.check_fingerprint("abc")                       # same code: fine
        try:
            G.check_fingerprint("def")
            raise AssertionError("a host with other code was accepted")
        except SystemExit as e:
            assert e.code == G.EXIT_ATTENTION
        j = G.tuning(1, "sgd")[0]
        assert G.finished_score(j["id"]) is None and j["id"] not in G._SCORES
        put(root, j, flat(0.4))
        assert abs(G.finished_score(j["id"]) - 0.4) < 1e-12


def test_partition_covers_every_block_once_and_keeps_the_sweeps_with_kappa_one():
    part = G.PLAN["partition"]
    assert set(part) == set(G.PLAN["hosts"]) and set(G.PLAN["slots"]) == set(G.PLAN["hosts"])
    every = [b for blocks in part.values() for b in blocks]
    wanted = [f"k{k:g}-{o}" for k in G.PLAN["conditions"] for o in G.OPTIMIZERS] + ["scaling"]
    assert sorted(every) == sorted(wanted), "each block on exactly one host"
    owner = next(h for h, blocks in part.items() if "scaling" in blocks)
    assert all(f"k{G.PLAN['scaling']['kappa']:g}-{o}" in part[owner] for o in G.OPTIMIZERS)
    saved = G.BLOCKS
    try:
        with Scratch():
            G.BLOCKS = {"k10-muon", "k100-adam"}
            listed = G.jobs()
            assert {(j["kappa"], j["optimizer"]) for j in listed} == {(10.0, "muon"), (100.0, "adam")}
            assert len(listed) == 300 and not G.sweeps_mine()
    finally:
        G.BLOCKS = saved


if __name__ == "__main__":
    failures = 0
    for name, test in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]:
        try:
            test()
            print(f"PASS {name}")
        except Exception as error:      # report every failure, not just the first
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
    print(f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
