"""Tests for the bracketing extension of the batch-size grid (icl.softmax_conditioning.batchbracket).

  PYTHONPATH=src python tests/test_batch_bracket.py
"""
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

from icl.softmax_conditioning import batchgrid as G
from icl.softmax_conditioning import batchbracket as B      # imported last: the queue writes under B.ROOT
from icl.softmax_conditioning import batchtrain as T
from icl.softmax_conditioning import queue

W = B.PLAN["score_examples"]


class Scratch:
    """An empty results folder and a synthetic finished grid (prior) for one test."""

    def __init__(self, prior=None):
        self.prior = prior or {}

    def __enter__(self):
        self.saved = (queue.ROOT, B.ROOT, B.BLOCKS, B.PRIOR)
        B.BLOCKS = None
        self.root = Path(tempfile.mkdtemp())
        for sub in ("outcomes", "claims", "runs"):
            (self.root / sub).mkdir()
        queue.ROOT = B.ROOT = self.root
        B.PRIOR = dict(source="test-source", device_prompt_sha256=None, torch=None, score_examples=W,
                       whole_examples=B.PLAN["training"]["examples"], runs=dict(self.prior))
        B.clear_cache()
        return self.root

    def __exit__(self, *exc):
        queue.ROOT, B.ROOT, B.BLOCKS, B.PRIOR = self.saved
        B.clear_cache()
        shutil.rmtree(self.root)


def flat(level):
    return [(e, level) for e in range(0, W + 1, 1024)]


def put(root, j, level, status="completed", steps=None):
    """A finished run of this study: outcome and metrics at a constant learned fraction."""
    queue.write_json(root / "outcomes" / f"{j['id']}.json",
                     dict(id=j["id"], status=status, steps=j["steps"] if steps is None else steps, source="test"))
    (root / "runs" / j["id"]).mkdir(parents=True, exist_ok=True)
    with (root / "runs" / j["id"] / "metrics.jsonl").open("w") as out:
        for examples, lf in flat(level):
            out.write(json.dumps(dict(examples=examples, step=examples // j["batch_size"], learned_fraction=lf)) + "\n")
    B.clear_cache()


def prior_entry(j, value, status="completed"):
    return dict(stage=j["stage"], status=status, steps=j["steps"], score=value if status == "completed" else None)


def grid_prior(kappa, opt, batch, best, level=0.3, best_level=0.5):
    """The finished grid's runs of one column: every grid setting at `level`, `best` at `best_level`."""
    runs = {}
    for s in G.settings(opt):
        if s["batch_size"] != batch:
            continue
        j = B.job(kappa, opt, s, B.PLAN["tune_seed"], "tune")
        hit = all(abs(j[k] - v) < 1e-12 for k, v in best.items())
        runs[j["id"]] = prior_entry(j, best_level if hit else level)
    return runs


def test_job_ids_and_fields_match_the_finished_grid():
    for opt in G.OPTIMIZERS:
        for s in G.settings(opt):
            for seed, stage in ((G.PLAN["tune_seed"], "tune"), (G.PLAN["confirm_seeds"][0], "confirm")):
                for k in G.PLAN["conditions"]:
                    assert B.job(k, opt, s, seed, stage) == G.job(k, opt, s, seed, stage), (opt, s, stage)
    j = B.job(1, "muon", dict(lr=0.01, momentum=0.8, aux_lr=1e-5, batch_size=16), 501, "tune")
    assert j["id"] == "k1-muon-lr0.01-m0.8-aux1e-05-B16-s501" and j["steps"] == 96000, j


def test_plan_reuses_the_finished_grid_settings():
    for key in ("training", "score_examples", "tune_seed", "confirm_seeds", "conditions"):
        assert B.PLAN[key] == G.PLAN[key], key
    assert T.identity(B.PLAN["training"]) == T.identity(G.PLAN["training"])
    assert set(G.PLAN["batch_sizes"]) <= set(B.PLAN["batch_sizes"])
    for opt, grid in G.PLAN["grids"].items():
        assert list(B.PLAN["ladders"][opt]) == list(grid), "same hyperparameters, same order (job ids)"
        for n, values in grid.items():
            ladder = B.PLAN["ladders"][opt][n]
            assert ladder == sorted(set(ladder)), (opt, n)
            for v in values:
                B.position(ladder, v)                      # raises if a grid value is off the ladder
            assert ladder[0] < min(values) or (n == "momentum" and opt == "sgd"), (opt, n, "room below")
            assert ladder[-1] > max(values), (opt, n, "room above")
    start = B.PLAN["start_from"]
    assert all(int(b) in B.PLAN["batch_sizes"] and v in G.PLAN["batch_sizes"] for b, v in start.items())
    assert set(int(b) for b in start) == set(B.PLAN["batch_sizes"]) - set(G.PLAN["batch_sizes"])


def test_neighbourhood():
    hood = B.neighbourhood("muon", dict(lr=0.01, momentum=0.9, aux_lr=1e-4))
    assert len(hood) == 27 and dict(lr=0.01, momentum=0.9, aux_lr=1e-4) in hood
    assert {h["momentum"] for h in hood} == {0.8, 0.9, 0.95} and {h["aux_lr"] for h in hood} == {1e-5, 1e-4, 1e-3}
    assert {h["lr"] for h in hood} == {0.003, 0.01, 0.03}
    assert len(B.neighbourhood("sgd", dict(lr=0.03, momentum=0.9))) == 9
    end = B.neighbourhood("adam", dict(lr=B.PLAN["ladders"]["adam"]["lr"][0], beta1=0.9, beta2=0.999))
    assert len(end) == 18, "one side of the learning-rate ladder is missing at its end"
    assert len(B.neighbourhood("sgd", dict(lr=0.03, momentum=0.0))) == 6


def test_small_batches_keep_seeds_apart():
    tr = B.PLAN["training"]
    most = tr["examples"] // min(B.PLAN["batch_sizes"])
    assert most <= tr["data_stride"] + 1
    seeds = sorted({B.PLAN["tune_seed"], *B.PLAN["confirm_seeds"], *G.PLAN["scaling"]["seeds"]})
    spans = sorted((T.data_seed(s, tr["data_stride"]), T.data_seed(s, tr["data_stride"]) + most) for s in seeds)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), spans
    try:
        B.job(1, "adam", dict(lr=1e-3, beta1=0.9, beta2=0.999, batch_size=8), 601, "confirm")
        raise AssertionError("batch 8 needs more updates than data_stride allows")
    except ValueError:
        pass
    for b in B.PLAN["batch_sizes"]:                      # every evaluation point is a whole number of updates
        points = {s * b for s in T.schedule(b, tr["examples"] // b, tr["eval"])}
        assert set(range(0, tr["eval"]["fine_until"] + 1, tr["eval"]["fine_every"])) <= points


def test_search_moves_until_the_best_is_bracketed():
    best = dict(lr=0.01, momentum=0.9, aux_lr=1e-4)
    with Scratch(grid_prior(1, "muon", 64, best)) as root:
        state = B.column(1, "muon", 64)
        assert state["best"]["id"] == B.job(1, "muon", dict(best, batch_size=64), 501, "tune")["id"]
        assert state["bracketed"] is None and len(state["missing"]) == 15, len(state["missing"])
        assert all(j["momentum"] == 0.8 or j["aux_lr"] == 1e-5 for j in state["missing"])
        winner = dict(lr=0.01, momentum=0.8, aux_lr=1e-5)
        for j in state["missing"]:
            put(root, j, 0.6 if B.setting_of(j) == winner else 0.4)
        state = B.column(1, "muon", 64)
        assert B.setting_of(state["best"]) == winner and state["bracketed"] is None
        assert {B.setting_of(j)["momentum"] for j in state["missing"]} <= {0.6, 0.8, 0.9}
        assert any(j["momentum"] == 0.6 for j in state["missing"]) and any(j["aux_lr"] == 1e-6 for j in state["missing"])
        assert not any(B.outcome(j["id"]) for j in state["missing"])
        listed = B.jobs()
        assert {j["id"] for j in state["missing"]} <= {j["id"] for j in listed}
        for j in state["missing"]:
            put(root, j, 0.1)
        state = B.column(1, "muon", 64)
        assert state["bracketed"] is not None and B.setting_of(state["bracketed"]) == winner
        conf = B.confirmations(1, "muon", 64, state["bracketed"])
        assert [c["seed"] for c in conf] == B.PLAN["confirm_seeds"]
        assert all(c["stage"] == "confirm" and c["probe"] and c["final_tests"] and c["batch_size"] == 64 for c in conf)
        assert {c["id"] for c in conf} <= {j["id"] for j in B.jobs()}
        assert not any(j["batch_size"] == 64 and j["stage"] == "tune" and j["kappa"] == 1 and j["optimizer"] == "muon"
                       for j in B.jobs()), "a bracketed column lists no more tuning"


def test_confirmations_reuse_the_finished_grid():
    best = dict(lr=0.0003, beta1=0.9, beta2=0.99)            # interior on every ladder within the old grid
    runs = grid_prior(10, "adam", 128, best)
    for j in B.neighbourhood("adam", best):
        cell = B.job(10, "adam", dict(j, batch_size=128), 501, "tune")
        runs.setdefault(cell["id"], prior_entry(cell, 0.3))
    chosen = B.job(10, "adam", dict(best, batch_size=128), 501, "tune")
    for c in B.confirmations(10, "adam", 128, chosen):
        runs[c["id"]] = prior_entry(c, None)
    with Scratch(runs):
        B.BLOCKS = {"k10-adam-B128"}
        state = B.column(10, "adam", 128)
        assert state["bracketed"]["id"] == chosen["id"] and not state["missing"]
        listed = B.jobs()
        assert len(listed) == 3 and all(B.outcome(j["id"]) is not None for j in listed), "nothing left to run"


def test_a_new_batch_size_starts_from_its_neighbour_and_runs_first():
    best = dict(lr=0.01, momentum=0.9, aux_lr=1e-4)
    with Scratch(grid_prior(100, "muon", 32, best)):
        B.BLOCKS = {"k100-muon-B16", "k100-adam-B32"}
        state = B.column(100, "muon", 16)
        assert state["best"] is None and state["centre"] == best and len(state["missing"]) == 27
        assert all(j["batch_size"] == 16 and j["steps"] == 96000 for j in state["missing"])
        listed = B.jobs()
        assert listed[0]["optimizer"] == "muon" and listed[0]["batch_size"] == 16
        assert [B.cost(j) for j in listed] == sorted((B.cost(j) for j in listed), reverse=True)
        assert B.column(100, "adam", 32)["issue"], "a column with no result and no start is reported"


def test_diverged_runs_and_infrastructure_failures():
    best = dict(lr=0.1, momentum=0.9)                         # the old grid's top learning rate
    # kappa = 10: SGD at kappa = 1 ranks by the whole run (plan whole_run_score), which put() does not write
    with Scratch(grid_prior(10, "sgd", 256, best)) as root:
        missing = B.column(10, "sgd", 256)["missing"]
        assert sorted((j["lr"], j["momentum"]) for j in missing) == [(0.3, 0.0), (0.3, 0.9), (0.3, 0.95)], missing
        diverged = next(j for j in missing if j["momentum"] == 0.9)
        put(root, diverged, 0.9, status="diverged")
        short = next(j for j in missing if j["momentum"] == 0.95)
        put(root, short, 0.95, steps=short["steps"] - 1)
        state = B.column(10, "sgd", 256)
        assert B.setting_of(state["best"]) == best, "diverged and unfinished runs are never the best"
        assert [j["momentum"] for j in state["missing"]] == [0.0]
        put(root, state["missing"][0], 0.1)
        state = B.column(10, "sgd", 256)
        assert state["bracketed"] is not None and B.setting_of(state["bracketed"]) == best
        cell = B.job(10, "sgd", dict(lr=0.03, momentum=0.0, batch_size=256), 501, "tune")   # in the old grid
        B.PRIOR["runs"][cell["id"]] = dict(stage="tune", status="infrastructure_failure", steps=None)
        B.clear_cache()
        state = B.column(10, "sgd", 256)
        assert state["bracketed"] is None and "infrastructure" in state["issue"]
        B.BLOCKS = {"k10-sgd-B256"}
        assert any("infrastructure" in p for p in B.problems()) and not B.jobs(), "a blocked column waits"


def test_a_best_at_the_end_of_a_ladder_is_reported_not_confirmed():
    top = B.PLAN["ladders"]["muon"]["lr"][-1]
    best = dict(lr=top, momentum=0.9, aux_lr=1e-4)
    runs = {}
    for c in B.neighbourhood("muon", best):
        cell = B.job(1, "muon", dict(c, batch_size=64), 501, "tune")
        runs[cell["id"]] = prior_entry(cell, 0.6 if c == best else 0.3)
    with Scratch(runs):
        B.BLOCKS = {"k1-muon-B64"}
        state = B.column(1, "muon", 64)
        assert not state["missing"] and B.setting_of(state["best"]) == best
        assert state["bracketed"] is None and "end of the ladder in lr" in state["issue"], state["issue"]
        assert not B.jobs(), "no confirmations for a best with no value tried above it"
        assert any("end of the ladder" in p for p in B.problems())
    floor = dict(lr=0.03, momentum=0.0)                      # SGD momentum 0 is a natural end, not a gap
    # (kappa = 10: SGD at kappa = 1 ranks by the whole run, which prior_entry() does not hold)
    runs = {}
    for c in B.neighbourhood("sgd", floor):
        cell = B.job(10, "sgd", dict(c, batch_size=64), 501, "tune")
        runs[cell["id"]] = prior_entry(cell, 0.6 if c == floor else 0.3)
    with Scratch(runs):
        state = B.column(10, "sgd", 64)
        assert state["issue"] is None and B.setting_of(state["bracketed"]) == floor


def test_natural_limits_are_not_ladder_ends():
    """plan["limits"]: Adam's beta1 0 and its highest beta2 end their ladders without being gaps to fill."""
    limits = B.PLAN["limits"]["adam"]
    assert limits["beta1"] == [B.PLAN["ladders"]["adam"]["beta1"][0]] == [0.0]
    assert limits["beta2"] == [B.PLAN["ladders"]["adam"]["beta2"][-1]]
    ladders = B.PLAN["ladders"]["adam"]
    edge = dict(optimizer="adam", lr=1e-4, beta1=0.0, beta2=ladders["beta2"][-1])
    assert B.ladder_ends(edge) == []
    assert B.ladder_ends(dict(edge, lr=ladders["lr"][-1])) == ["lr"]          # a real end is still reported
    assert B.ladder_ends(dict(edge, beta2=ladders["beta2"][0])) == ["beta2"]  # only the listed limit is exempt
    best = dict(lr=1e-4, beta1=0.0, beta2=ladders["beta2"][-1])
    runs = {}
    for c in B.neighbourhood("adam", best):
        cell = B.job(10, "adam", dict(c, batch_size=16), 501, "tune")
        runs[cell["id"]] = prior_entry(cell, 0.6 if c == best else 0.3)
    assert len(runs) == 3 * 2 * 2                                             # one-sided at both limits
    with Scratch(runs):
        B.BLOCKS = {"k10-adam-B16"}
        state = B.column(10, "adam", 16)
        assert state["issue"] is None and B.setting_of(state["bracketed"]) == best
        assert {j["seed"] for j in B.jobs()} == set(B.PLAN["confirm_seeds"])

def test_a_column_waits_for_its_running_tuning_runs():
    best = dict(lr=0.0003, beta1=0.9, beta2=0.99)
    runs = {}
    for c in B.neighbourhood("adam", best):
        cell = B.job(10, "adam", dict(c, batch_size=128), 501, "tune")
        runs[cell["id"]] = prior_entry(cell, 0.6 if c == best else 0.3)
    stale = B.job(10, "adam", dict(lr=0.003, beta1=0.98, beta2=0.9999, batch_size=128), 501, "tune")
    with Scratch(runs) as root:
        B.BLOCKS = {"k10-adam-B128"}
        assert queue.claim(stale["id"]) is not None          # an earlier neighbourhood's run, still running
        state = B.column(10, "adam", 128, B.running_here())
        assert state["bracketed"] is None and state["waiting"] == [stale["id"]] and not state["issue"]
        assert not B.jobs(), "no confirmations while a run of the column could still win"
        put(root, stale, 0.7)                                 # it finishes and wins: the search moves there
        state = B.column(10, "adam", 128, B.running_here())
        assert B.setting_of(state["best"]) == B.setting_of(stale) and state["missing"] and not state["waiting"]
        assert {j["id"] for j in state["missing"]} <= {j["id"] for j in B.jobs()}


def test_ties_go_to_the_lower_learning_rate_then_lower_ladder_positions():
    with Scratch() as root:
        a = B.job(1, "adam", dict(lr=1e-3, beta1=0.9, beta2=0.999, batch_size=32), 501, "tune")
        b = B.job(1, "adam", dict(lr=3e-4, beta1=0.95, beta2=0.999, batch_size=32), 501, "tune")
        c = B.job(1, "adam", dict(lr=3e-4, beta1=0.9, beta2=0.999, batch_size=32), 501, "tune")
        for j in (a, b, c):
            put(root, j, 0.5)
        assert B.best_of([a, b, c])["id"] == c["id"]


def test_score_matches_the_finished_grid():
    rng = random.Random(0)
    for _ in range(20):
        rows = [dict(examples=e, learned_fraction=rng.random()) for e in range(0, W + 1, 1024)]
        assert B.score(rows) == G.score(rows)
    assert B.score(rows[:-1]) is None


def whole_run_points():
    """Evaluation points of a whole run, as training writes them."""
    ev = B.PLAN["training"]["eval"]
    points = list(range(0, ev["fine_until"] + 1, ev["fine_every"]))
    return points + list(range(ev["fine_until"] + ev["every"], B.PLAN["training"]["examples"] + 1, ev["every"]))


def put_whole(root, j, level):
    """A finished run of this study with metrics over the whole run; level(prompts) is the learned fraction."""
    queue.write_json(root / "outcomes" / f"{j['id']}.json",
                     dict(id=j["id"], status="completed", steps=j["steps"], source="test"))
    (root / "runs" / j["id"]).mkdir(parents=True, exist_ok=True)
    with (root / "runs" / j["id"] / "metrics.jsonl").open("w") as out:
        for e in whole_run_points():
            out.write(json.dumps(dict(examples=e, step=e // j["batch_size"], learned_fraction=level(e))) + "\n")
    B.clear_cache()


def test_sgd_at_kappa_1_ranks_by_the_whole_run():
    total = B.PLAN["training"]["examples"]
    assert B.PLAN["whole_run_score"] == [[1, "sgd"]]
    assert B.window(1, "sgd") == total and B.window(1.0, "sgd") == total
    assert B.window(10, "sgd") == W and B.window(100, "sgd") == W and B.window(1, "muon") == W and B.window(1, "adam") == W
    early = dict(lr=1e-3, momentum=0.0, batch_size=64)     # a little learning from the start, no more later
    late = dict(lr=3e-3, momentum=0.9, batch_size=64)      # nothing in the first W prompts, learns afterwards
    late_whole = (12800 * 0.25 + (total - W - 12800) * 0.5) / total
    for kappa in (1, 10):
        a = B.job(kappa, "sgd", early, 501, "tune")
        b = B.job(kappa, "sgd", late, 501, "tune")
        want = b if kappa == 1 else a
        with Scratch() as root:                          # this study's runs: scored from their metrics
            put_whole(root, a, lambda e: 0.02)
            put_whole(root, b, lambda e: 0.0 if e <= W else 0.5)
            assert B.finished_score(b["id"]) == 0.0 and abs(B.finished_score(a["id"]) - 0.02) < 1e-12
            assert abs(B.finished_score(b["id"], total) - late_whole) < 1e-12
            assert B.best_of([a, b])["id"] == want["id"]
            assert B.column(kappa, "sgd", 64)["best"]["id"] == want["id"]
        prior = {a["id"]: dict(prior_entry(a, 0.02), score_whole=0.02), b["id"]: dict(prior_entry(b, 0.0), score_whole=0.41)}
        with Scratch(prior):                             # the finished grid's runs: scored from prior.json
            assert B.best_of([a, b])["id"] == want["id"]
            assert B.column(kappa, "sgd", 64)["best"]["id"] == want["id"]


def test_the_prior_carries_whole_run_scores():
    scored = [e for e in B.PRIOR["runs"].values() if e.get("score") is not None]
    assert len(scored) > 1000 and all(e.get("score_whole") is not None for e in scored)
    assert B.PRIOR["whole_examples"] == B.PLAN["training"]["examples"]


def test_checks_refuse_other_code_other_prompts_and_smoke_plans_on_the_real_folders():
    with Scratch() as root:
        try:
            B.check_prior("another-source")
            raise AssertionError("a prior with no runs was accepted")
        except SystemExit as e:
            assert e.code == B.EXIT_ATTENTION
        B.PRIOR["runs"] = {"x": {}}
        try:
            B.check_prior("another-source")
            raise AssertionError("a prior from other code was accepted")
        except SystemExit as e:
            assert e.code == B.EXIT_ATTENTION
        B.check_prior("test-source")
        B.PRIOR["runs"] = {"x": dict(stage="tune", status="completed", score=0.3)}
        try:
            B.check_prior("test-source")
            raise AssertionError("a prior without whole-run scores was accepted")
        except SystemExit as e:
            assert e.code == B.EXIT_ATTENTION
        B.PRIOR["runs"] = {"x": dict(stage="tune", status="completed", score=0.3, score_whole=0.4)}
        B.check_prior("test-source")
        B.PRIOR["score_examples"] = W // 2
        try:
            B.check_prior("test-source")
            raise AssertionError("a prior scored over another window was accepted")
        except SystemExit as e:
            assert e.code == B.EXIT_ATTENTION
        B.PRIOR["score_examples"] = W
        j = B.job(1, "sgd", dict(lr=0.01, momentum=0.9, batch_size=512), 501, "tune")
        (root / "runs" / j["id"]).mkdir(parents=True)
        queue.write_json(root / "runs" / j["id"] / "job.json", dict(j, source="not-this-code"))
        try:
            B.run_trial(j["id"])
            raise AssertionError("trial ran with another code version")
        except SystemExit as e:
            assert e.code == B.EXIT_ATTENTION
        B.check_fingerprint("abc")
        try:
            B.check_fingerprint("def")
            raise AssertionError("a host with other code was accepted")
        except SystemExit as e:
            assert e.code == B.EXIT_ATTENTION
    saved = (B.PLAN_PATH, B.ROOT)
    try:
        reals = B.real_roots()
        assert len(reals) == 2, reals
        for real in reals:
            B.PLAN_PATH, B.ROOT = Path("/tmp/some-smoke-plan.json"), real
            try:
                B.check_environment()
                raise AssertionError(f"smoke plan accepted for {real}")
            except SystemExit as e:
                assert e.code == B.EXIT_ATTENTION
        B.ROOT = Path("/tmp/some-smoke-root")
        B.check_environment()
    finally:
        B.PLAN_PATH, B.ROOT = saved


def test_partition_covers_every_column_once():
    part = B.PLAN["partition"]
    assert set(part) == set(B.PLAN["hosts"]) == set(B.PLAN["slots"])
    every = sorted(c for blocks in part.values() for c in blocks)
    assert every == sorted(B.name(*c) for c in B.columns()), "each column on exactly one host"


if __name__ == "__main__":
    failures = 0
    for name_, test in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]:
        try:
            test()
            print(f"PASS {name_}")
        except Exception as error:      # report every failure, not just the first
            failures += 1
            print(f"FAIL {name_}: {type(error).__name__}: {error}")
    print(f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
