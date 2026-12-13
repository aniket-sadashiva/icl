"""Tests of batchsweep.py's column logic and run settings (run on armada; writes only to a scratch folder).

  python test_batchsweep.py <path to batchsweep.py>
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

SCRATCH = Path(tempfile.mkdtemp(prefix="batchsweep-test-"))
os.environ["BATCHSWEEP_ROOT"] = str(SCRATCH)
os.environ.pop("BATCHSWEEP_SMOKE", None)
spec = importlib.util.spec_from_file_location("batchsweep", sys.argv[1])
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
hp = B.hp
for sub in ("outcomes", "claims", "errors", "runs"):
    (SCRATCH / sub).mkdir()

HP_STATE = {}          # (k, opt) -> fake hp block state


def fake_hp_block(k, opt):
    return HP_STATE.get((k, opt), dict(stage="grid", best=None, issue=None, missing=[1], ends=[]))


B.hp_block = fake_hp_block
# the frozen starts used 2026-12-06 ~23:00 to 2026-12-07 ~12:40 (the module's FROZEN_START is empty since): a fixture
FROZEN = {(10, "adamw"): dict(lr=1e-4, beta1=0.9, beta2=0.95), (10, "muon"): dict(lr=2e-3, momentum=0.95, aux_lr=3e-5),
          (1, "adamw"): dict(lr=1e-4, beta1=0.95, beta2=0.99), (1, "muon"): dict(lr=1e-3, momentum=0.95, aux_lr=3e-5)}
assert B.FROZEN_START == {}, B.FROZEN_START
B.FROZEN_START = {}    # the tests below exercise the hp-sweep start; test_frozen_starts_... uses FROZEN


def reset():
    for p in (SCRATCH / "outcomes").glob("*.json"):
        p.unlink()
    B._FINAL.clear()
    B._PASS.clear()
    HP_STATE.clear()


def put(j, validation, status="completed"):
    B.sweep.write(SCRATCH / "outcomes" / (j["id"] + ".json"),
                  dict(id=j["id"], status=status, validation=validation if status == "completed" else None))
    B._PASS.clear()


def ids(jobs):
    return sorted(j["id"] for j in jobs)


def test_settings_scale_with_the_batch_and_match_the_hp_sweep_at_64():
    for b in B.BATCHES:
        j = B.job(10, "sgd", b, dict(lr=3e-4, momentum=0.9))
        common, spec = B.settings(j)
        assert common["batch_size"] == b and spec["steps"] * b == 2_560_000
        assert common["curriculum_interval"] * b == 128_000 and common["eval_every"] * b == 64_000
        assert common["save_every"] * b == 320_000
        assert common["sgd_lr"] == 3e-4 and common["sgd_momentum"] == 0.9 and spec["optimizer"] == "sgd"
    # at batch 64 the settings are the hp sweep's, key for key
    a = B.job(100, "adamw", 64, dict(lr=1e-4, beta1=0.9, beta2=0.999))
    ha = hp.adam_job(100, 1e-4, 0.9, 0.999)
    assert B.settings(a)[0] == hp.settings(ha)[0]
    assert B.settings(a)[1]["steps"] == hp.settings(ha)[1]["steps"] == 40_000
    m = B.job(1, "muon", 64, dict(lr=1e-3, momentum=0.95, aux_lr=1e-4))
    hm = hp.muon_job(1, 1e-3, 0.95, 1e-4)
    assert B.settings(m)[0] == hp.settings(hm)[0]
    assert B.job(1, "muon", 32, dict(lr=1e-3, momentum=0.95, aux_lr=1e-4))["id"] == "k1-muon-B32-lr0.001-m0.95-aux0.0001-nes1-s501"


def test_sgd_at_64_searches_lr_and_momentum_and_moves_to_a_better_step():
    reset()
    s = B.column(1, "sgd", 64)
    assert s["stage"] == "searching" and len(s["missing"]) == 5
    want = {(3e-4, 0.9), (1e-4, 0.9), (1e-3, 0.9), (3e-4, 0.8), (3e-4, 0.95)}
    assert {(j["lr"], j["momentum"]) for j in s["missing"]} == want
    for j in s["missing"]:
        put(j, 0.03 if (j["lr"], j["momentum"]) == (1e-3, 0.9) else 0.05)
    s = B.column(1, "sgd", 64)
    assert (s["best"]["lr"], s["best"]["momentum"]) == (1e-3, 0.9) and s["stage"] == "searching"
    assert {(j["lr"], j["momentum"]) for j in s["missing"]} == {(3e-3, 0.9), (1e-3, 0.8), (1e-3, 0.95)}
    for j in s["missing"]:
        put(j, 0.04)
    s = B.column(1, "sgd", 64)
    assert s["stage"] == "bracketed" and (s["best"]["lr"], s["best"]["momentum"]) == (1e-3, 0.9)


def test_other_batches_wait_for_their_start_then_search_the_learning_rate_only():
    reset()
    assert B.column(100, "adamw", 128)["stage"] == "waiting"
    assert B.column(100, "sgd", 128)["stage"] == "waiting"
    HP_STATE[(100, "adamw")] = dict(stage="bracketed", best=hp.adam_job(100, 1e-4, 0.9, 0.999), issue=None)
    B._PASS.clear()                                # a new supervisor pass sees the hp sweep's new state
    s = B.column(100, "adamw", 128)
    assert s["stage"] == "searching"
    assert {j["lr"] for j in s["missing"]} == {3e-5, 1e-4, 3e-4}
    assert all(j["beta1"] == 0.9 and j["beta2"] == 0.999 and j["batch_size"] == 128 for j in s["missing"])
    HP_STATE[(100, "muon")] = dict(stage="bracketed", best=hp.muon_job(100, 1e-3, 0.9, 3e-5), issue=None)
    B._PASS.clear()
    s = B.column(100, "muon", 256)
    assert {j["lr"] for j in s["missing"]} == {3e-4, 1e-3, 2e-3}
    assert all(j["momentum"] == 0.9 and j["aux_lr"] == 3e-5 and j["nesterov"] for j in s["missing"])
    # batch-64 AdamW/Muon columns are the hp sweep's: nothing listed here
    assert B.column(100, "adamw", 64)["stage"] == "bracketed" and not B.column(100, "adamw", 64)["missing"]
    assert not any(j["batch_size"] == 64 and j["optimizer"] != "sgd" for j in B.jobs())


def test_edges_no_learning_and_blocked_columns():
    reset()
    HP_STATE[(10, "adamw")] = dict(stage="bracketed", best=hp.adam_job(10, 1e-3, 0.9, 0.99), issue=None)
    s = B.column(10, "adamw", 256)
    for j in s["missing"]:
        put(j, 0.01 if j["lr"] == 3e-3 else 0.02)
    s = B.column(10, "adamw", 256)                 # best at the ladder top
    assert s["stage"] == "edge" and s["ends"] == ["lr"], s
    reset()
    s = B.column(1, "sgd", 64)
    for j in s["missing"]:
        put(j, 0.97 if j["lr"] != 1e-3 else 0.96)
    s = B.column(1, "sgd", 64)                     # nothing learned: no move to the noise-lowest run, settled
    assert s["stage"] == "no learning" and s["best"]["lr"] == 1e-3 and not s["missing"], s
    t = B.column(1, "sgd", 128)                    # skipped (the user, 2026-12-06): fewer updates will not learn
    assert t["stage"] == "no learning" and not t["missing"] and "did not learn" in t["issue"], t
    assert not any(j["condition"] == 1 and j["optimizer"] == "sgd" for j in B.jobs())
    reset()
    s = B.column(1, "sgd", 64)                     # one step learns: the search moves there as before
    for j in s["missing"]:
        put(j, 0.5 if j["lr"] == 1e-3 else 0.97)
    s = B.column(1, "sgd", 64)
    assert s["stage"] == "searching" and s["best"]["lr"] == 1e-3
    assert {(j["lr"], j["momentum"]) for j in s["missing"]} == {(3e-3, 0.9), (1e-3, 0.8), (1e-3, 0.95)}
    reset()
    s = B.column(10, "sgd", 64)
    for j in s["missing"]:
        put(j, None, status="invalid")
    assert B.column(10, "sgd", 64)["stage"] == "blocked"
    reset()
    s = B.column(10, "sgd", 64)
    put(s["missing"][0], None, status="infrastructure_failure")
    assert B.column(10, "sgd", 64)["stage"] == "blocked"


def test_momentum_zero_is_a_natural_end_for_sgd():
    reset()
    s = B.column(100, "sgd", 64)
    for j in s["missing"]:
        put(j, 0.02 if (j["lr"], j["momentum"]) == (3e-4, 0.8) else 0.05)
    for _ in range(4):                             # walk down the momentum ladder to 0
        s = B.column(100, "sgd", 64)
        if s["stage"] != "searching":
            break
        for j in s["missing"]:
            put(j, 0.01 if j["momentum"] < s["best"]["momentum"] and j["lr"] == 3e-4 else 0.05)
    s = B.column(100, "sgd", 64)
    assert s["best"]["momentum"] == 0.0 and s["stage"] == "bracketed", s


def test_order_puts_sgd_at_64_first():
    reset()
    first = B.jobs()[0]
    assert first["optimizer"] == "sgd" and first["batch_size"] == 64 and first["condition"] == 100
    B.FROZEN_START = dict(FROZEN)                  # AdamW/Muon at 128/256 listed too: every SGD 64 step comes first
    try:
        B._PASS.clear()
        kinds = [(j["optimizer"] == "sgd" and j["batch_size"] == 64) for j in B.jobs()]
        assert any(not x for x in kinds) and kinds == sorted(kinds, reverse=True), kinds
    finally:
        B.FROZEN_START = {}
        B._PASS.clear()


def test_order_runs_muon_at_128_256_before_sgd_and_adamw_there():
    reset()
    B.FROZEN_START = dict(FROZEN)                  # AdamW/Muon at 128/256 listed: Muon's (longest) runs go first
    try:
        B._PASS.clear()
        listed = B.jobs()
        rank = [0 if (j["optimizer"] == "sgd" and j["batch_size"] == 64) else
                {"muon": 1, "sgd": 2, "adamw": 3}[j["optimizer"]] for j in listed]
        assert rank == sorted(rank) and {0, 1, 3} <= set(rank), rank
        assert all(j["batch_size"] != 64 for j in listed if j["optimizer"] != "sgd")
    finally:
        B.FROZEN_START = {}
        B._PASS.clear()


def test_frozen_starts_run_without_waiting_for_the_hp_sweep():
    reset()
    assert B.column(10, "adamw", 128)["stage"] == "waiting"
    B.FROZEN_START = dict(FROZEN)
    try:
        B._PASS.clear()
        for k, opt in FROZEN:
            for b in (128, 256):
                s = B.column(k, opt, b)
                assert s["stage"] == "searching" and len(s["missing"]) == 3, (k, opt, b, s)
                start = FROZEN[(k, opt)]
                assert all(all(j[n] == v for n, v in start.items() if n != "lr") for j in s["missing"])
                assert sorted(j["lr"] for j in s["missing"])[1] == start["lr"]
        # the preview ids are this sweep's start cells (so the preview runs are reused; kappa 10 Muon's no longer, see FROZEN_START)
        assert B.job(10, "muon", 128, FROZEN[(10, "muon")])["id"] == "k10-muon-B128-lr0.002-m0.95-aux3e-05-nes1-s501"
        assert B.job(1, "muon", 256, FROZEN[(1, "muon")])["id"] == "k1-muon-B256-lr0.001-m0.95-aux3e-05-nes1-s501"
        assert B.job(1, "adamw", 256, FROZEN[(1, "adamw")])["id"] == "k1-adamw-B256-lr0.0001-b1_0.95-b2_0.99-s501"
        assert B.column(100, "adamw", 128)["stage"] == "waiting"     # kappa 100 still follows the hp sweep
    finally:
        B.FROZEN_START = {}
        B._PASS.clear()


def test_this_sweep_leaves_a_slot_only_while_the_hp_sweep_can_start_there():
    saved = (B.hp_job_waiting, hp.slots, hp.my_training_jobs)
    try:
        B.hp_job_waiting = lambda: True
        hp.slots, hp.my_training_jobs = (lambda: 2), (lambda: 1)
        assert B.hp_can_start_here()
        hp.my_training_jobs = lambda: 2                # the hp sweep is at its own limit here
        assert not B.hp_can_start_here()
        B.hp_job_waiting = lambda: False
        hp.my_training_jobs = lambda: 0
        assert not B.hp_can_start_here()
    finally:
        B.hp_job_waiting, hp.slots, hp.my_training_jobs = saved


def test_an_hp_best_off_this_sweeps_ladder_blocks_its_columns_instead_of_crashing():
    reset()
    HP_STATE[(1, "muon")] = dict(stage="bracketed", best=hp.muon_job(1, 7e-4, 0.9, 1e-4), issue=None)
    s = B.column(1, "muon", 128)
    assert s["stage"] == "blocked" and "not on LR_LADDERS" in s["issue"] and not s["missing"]


class Pass:
    """supervise_pass() on one column, with host and hp-sweep queries stubbed."""

    def __init__(self, columns, trials=0, alive=False):
        self.saved = {n: getattr(B, n) for n in ("columns", "load_hp", "my_training_jobs", "my_batch_trials",
                                                  "hp_job_waiting", "hp_unfinished", "alive")}
        B.columns = lambda: list(columns)
        B.load_hp = lambda: False
        B.my_training_jobs = lambda: trials
        B.my_batch_trials = lambda: trials
        B.hp_job_waiting = lambda: False
        B.hp_unfinished = lambda: False
        B.alive = lambda pid, key: alive
        self.lines = []

    def __call__(self):
        B._PASS.clear()
        return B.supervise_pass({}, dict(held=None, yielded=False, announced=set()), self.lines.append)

    def restore(self):
        for n, v in self.saved.items():
            setattr(B, n, v)


def settle_sgd_64(k):
    s = B.column(k, "sgd", 64)
    for j in s["missing"]:
        put(j, 0.02 if (j["lr"], j["momentum"]) == (3e-4, 0.9) else 0.05)
    assert B.column(k, "sgd", 64)["stage"] == "bracketed"


def test_the_supervisor_exits_only_when_nothing_of_the_sweep_is_open():
    reset()
    settle_sgd_64(100)
    for p in (SCRATCH / "claims").glob("*"):
        p.unlink()
    run = Pass([(100, "sgd", 64)])
    try:
        assert run() is True, run.lines                      # settled, nothing open: exit
        assert any("settled; supervisor exiting" in line for line in run.lines)
    finally:
        run.restore()
    # a trial of an earlier supervisor still running, outside the column's current steps: no exit
    stray = B.job(100, "sgd", 64, dict(lr=1e-5, momentum=0.9))
    (SCRATCH / "claims" / f"{stray['id']}.try1").write_text(f"{B.HOST} {0} 4242\n")
    run = Pass([(100, "sgd", 64)], alive=True)
    try:
        assert run() is False, run.lines
    finally:
        run.restore()
        (SCRATCH / "claims" / f"{stray['id']}.try1").unlink()
    run = Pass([(100, "sgd", 64)], trials=1)                 # a trial of this sweep still runs here: no exit
    try:
        assert run() is False, run.lines
    finally:
        run.restore()


def test_the_supervisor_waits_for_columns_waiting_on_the_hp_sweep_even_at_an_hp_edge():
    reset()
    settle_sgd_64(100)
    HP_STATE[(100, "adamw")] = dict(stage="edge", best=hp.adam_job(100, 1e-3, 0.9, 0.999), issue="extend lr")
    assert B.column(100, "adamw", 128)["stage"] == "waiting"
    run = Pass([(100, "sgd", 64), (100, "adamw", 128), (100, "adamw", 64)])
    try:
        assert run() is False, run.lines
        assert any("NEEDS ATTENTION - kappa 100 adamw batch 64" in line for line in run.lines), run.lines
    finally:
        run.restore()


def test_the_table_counts_finished_runs():
    reset()
    settle_sgd_64(10)
    text, done, total = B.table()
    assert done == 5 and total >= done, (done, total)


if __name__ == "__main__":
    failures = 0
    try:
        for name, test in [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]:
            try:
                test()
                print(f"PASS {name}")
            except Exception as error:
                failures += 1
                print(f"FAIL {name}: {type(error).__name__}: {error}")
    finally:
        shutil.rmtree(SCRATCH)
    print(f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
