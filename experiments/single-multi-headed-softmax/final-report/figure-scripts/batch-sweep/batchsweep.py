#!/usr/bin/env python
"""Batch-size sweep of the Garg model: AdamW, Muon and SGD at kappa = 100, 1 and 10 (A100, seed 501).

Requested 2026-12-06 by the user, for comparison plots of the three optimizers at the same batch size, as in
the one-layer softmax study. The user's choices: one seed for now (no confirmation seeds), only the learning
rate bracketed at batch sizes other than 64, and the same number of training examples in every run.

Batch sizes 64, 128, 256 (32 dropped by the user on 2026-12-06 to finish sooner: its runs were about half the
compute). Every run sees 2,560,000 training prompts (the protocol's 40,000 updates at batch
64): 40,000 / 20,000 / 10,000 updates. The curriculum, the evaluation schedule and the checkpoints are
stepped by prompts (every 128,000, 64,000 and 320,000 prompts: 2,000, 1,000 and 5,000 updates at batch 64), and
evaluation always draws its episodes in chunks of 64, so every batch size is validated on exactly the episodes
the batch-64 runs see.

A column is one kappa, optimizer and batch size:
  - AdamW and Muon at batch 64: the hp sweep (hp-sweep-20261123), every hyperparameter bracketed there; its
    best run is this column's result. Nothing runs here for them.
  - AdamW and Muon at batch 128, 256: the learning rate is searched on LR_LADDERS[opt]; every other
    hyperparameter is held at the hp sweep's best for the same kappa (AdamW beta1, beta2, no warmup; Muon
    momentum, non-Muon Adam rate, Nesterov on). Such a column waits until the hp sweep has bracketed that block.
  - SGD at batch 64: learning rate and momentum (LR_LADDERS["sgd"], SGD_MOMENTUM), starting at SGD_START (the
    earlier conditioning sweep's best at kappa 10 and 100; nothing learned at kappa 1 there).
  - SGD at batch 128, 256: the learning rate is searched; momentum is held at SGD's batch-64 best for the
    same kappa, so these columns wait for that one.
Search in a column (as in the hp sweep, starting from a setting instead of a grid): the centre is the column's
best usable run (lowest validation NMSE at 40 examples at the last update; ties to the lower learning rate,
then to lower ladder positions), or the start setting before any result. The centre and one ladder step below
and above it in each searched hyperparameter (the others held) are run; when a step beats the centre, it
becomes the centre. The column is bracketed once every step around its best has run and the best is not at
the end of a ladder; a best at the end stops at stage "edge" for a person to extend the ladder (SGD momentum 0,
plain SGD, is a natural end). A failed or diverged run is never the best. A column whose best is still at or
above NO_LEARNING validation NMSE once every step around it has run is settled as "no learning" instead of
searched further (its differences are noise: e.g. SGD at kappa 1, which learned nothing in the earlier sweep).
SGD's other batch sizes start once SGD at batch 64 is bracketed or settled as no learning.

Scheduling: the hp sweep always goes first. This supervisor starts a job only when every hp-sweep job that
could start is running (none is waiting for a slot), and only while fewer than slots() - HP_RESERVE of my training
jobs (hp sweep and this sweep together) run on the host; HP_RESERVE slots stay free for the hp sweep's next
bracketing steps while it is unfinished. The hp supervisor does not count this sweep's trials, so when its new
steps outnumber the free slots the GPU briefly runs more trials than slots (under MPS this costs speed, not
results). slots() is this folder's slots-<host> file if present, else the hp sweep's. Within this sweep: kappa 100, 1, 10; SGD at batch 64 first
in each kappa (its other batch sizes wait for it), then batch 128, 256. A supervisor
never starts a job while another user's process is on its GPU. Trials join the user's private CUDA MPS daemon
when keep_supervising.sh finds mps-<host>.env (as in the hp sweep; results are bit-identical with and without).

The hp sweep's module is reloaded whenever hpsweep.py changes (e.g. a ladder extended at an "edge"). An hp best
whose learning rate is not on LR_LADDERS blocks the dependent columns (reported) instead of crashing. One
supervisor per host (a lock); it exits only when every column is settled, no claim of this sweep is open on any
host and no trial of this sweep runs here.

Usage:  batchsweep.py supervise | trial <id> | status
BATCHSWEEP_ROOT=<folder> puts claims, outcomes and runs elsewhere (tests); BATCHSWEEP_SMOKE=1 (only with a
BATCHSWEEP_ROOT) shrinks every run to 25,600 prompts for a smoke test.
"""
import argparse
import fcntl
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
HERE = Path(os.environ.get("BATCHSWEEP_ROOT", CODE)).resolve()
SWEEP = CODE.parent
HP_DIR = SWEEP / "hp-sweep-20261123"
sys.path.insert(0, str(SWEEP))
import sweep  # noqa: E402  (frozen sweep module: protocol, atomic write/load, source verification)

hp = usable = None
_HP_MTIME = None


def load_hp():
    """(Re)load the hp sweep's own module (hp.HERE is its folder; only read from here) when hpsweep.py changed.
    True if it was (re)loaded. A failed reload keeps the module already loaded and is retried next pass."""
    global hp, usable, _HP_MTIME
    mtime = (HP_DIR / "hpsweep.py").stat().st_mtime
    if mtime == _HP_MTIME:
        return False
    spec = importlib.util.spec_from_file_location("hpsweep", HP_DIR / "hpsweep.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        if hp is None:
            raise
        return False
    hp, usable, _HP_MTIME = module, module.usable, mtime     # usable: completed with a finite validation NMSE
    return True


load_hp()

SEED = 501
KAPPAS = (100, 10, 1)      # scheduling order (the user, 2026-12-06: kappa 10 before kappa 1)
OPTIMIZERS = ("adamw", "muon", "sgd")
BATCHES = (64, 128, 256)
SMOKE = os.environ.get("BATCHSWEEP_SMOKE") == "1"
if SMOKE and HERE == CODE:
    raise SystemExit("BATCHSWEEP_SMOKE needs BATCHSWEEP_ROOT: a smoke test must not write into the sweep's folder")
PROMPTS = 25_600 if SMOKE else 40_000 * 64          # training prompts per run
CURRICULUM_PROMPTS = 6_400 if SMOKE else 2_000 * 64  # one curriculum step (2,000 updates at batch 64)
EVAL_PROMPTS = 6_400 if SMOKE else 1_000 * 64        # evaluation interval (protocol eval_every 1,000 at batch 64)
SAVE_PROMPTS = 12_800 if SMOKE else 5_000 * 64       # checkpoint interval (protocol save_every 5,000 at batch 64)
EVAL_CHUNK = 64                                      # evaluation chunk at every batch size
for _b in BATCHES:
    assert all(n % _b == 0 for n in (PROMPTS, CURRICULUM_PROMPTS, EVAL_PROMPTS, SAVE_PROMPTS)), _b
LR_LADDERS = {"adamw": (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3),
              "muon": (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2),
              "sgd": (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)}
SGD_MOMENTUM = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99)
SGD_START = dict(lr=3e-4, momentum=0.9)
# The user, 2026-12-06 ~23:00 ("we need all results by monday morning"): the batch 128/256 AdamW/Muon columns at kappa 10
# and 1 start now from the hp sweep's best batch-64 setting so far (the settings the preview runs used) instead of
# waiting for its bracketing; kappa 100's blocks were already bracketed. When those hp blocks finish, any column whose
# start differs from their final best is flagged in the write-up.
# 2026-12-07 ~02:30: kappa 10 Muon's start moved from aux_lr 1e-4 to 3e-5, because the hp sweep's bracketing step at
# aux_lr 3e-5 beat it at batch 64 (0.00226 vs 0.00256) before any batch 128/256 lr step had run; only its two
# preview runs (aux_lr 1e-4) are left out of those columns.
# 2026-12-07 ~12:40: the hp sweep finished, every block bracketed, so FROZEN_START is empty again and every column
# starts from the hp sweep's final batch-64 best (the original rule). That changed only kappa 10 and 1 Muon (aux_lr
# 3e-5 -> 1e-5; 0.00206 vs 0.00226 at kappa 10, 0.00209 vs 0.00229 at kappa 1); no lr step had run in those columns.
# AdamW's final bests equal the frozen starts. Values until then (kappa 10 Muon aux_lr 1e-4 before ~02:30):
#   (10, "adamw"): lr 1e-4, b1 0.9, b2 0.95; (10, "muon"): lr 2e-3, m 0.95, aux 3e-5;
#   (1, "adamw"): lr 1e-4, b1 0.95, b2 0.99; (1, "muon"): lr 1e-3, m 0.95, aux 3e-5.
FROZEN_START = {}
NATURAL_ENDS = {("sgd", "momentum", 0.0)}            # plain SGD: the momentum ladder ends there by nature
NO_LEARNING = 0.9                                    # validation NMSE at or above this: the model learned nothing
NAMES = {"adamw": ("lr", "beta1", "beta2"), "muon": ("lr", "momentum", "aux_lr"), "sgd": ("lr", "momentum")}
GPU_SLOTS = {"armada": 4, "armada-fpga": 3}
HP_RESERVE = 0         # slots kept free for the hp sweep while it is unfinished. 1 until 2026-12-06 ~23:00; since then the
                       # hp sweep keeps its own share (its slots file) and this sweep fills the rest (hp_can_start_here)
HOSTS = ("armada", "armada-fpga")
HOST = socket.gethostname().split(".")[0]
_FINAL = {}          # id -> outcome, once written (outcomes are never rewritten)
_LOCK = None         # this host's supervisor lock, held while it runs
_PASS = {}           # column and hp-block states, valid for one supervisor pass or one status table


def hp_block(k, opt):
    if ("hp", k, opt) not in _PASS:
        _PASS[("hp", k, opt)] = hp.block(k, opt)
    return _PASS[("hp", k, opt)]


def job(k, opt, batch, s):
    """The run of optimizer `opt` at batch size `batch` with setting `s` (a value for every NAMES[opt])."""
    s = {n: float(f"{s[n]:.6g}") for n in NAMES[opt]}
    base = dict(stage="screen", condition=k, optimizer=opt, seed=SEED, batch_size=batch, block="batch", **s)
    if opt == "adamw":
        return dict(base, id=f"k{k}-adamw-B{batch}-lr{s['lr']:g}-b1_{s['beta1']:g}-b2_{s['beta2']:g}-s{SEED}",
                    second=s["beta2"], warmup=0)
    if opt == "muon":
        return dict(base, id=f"k{k}-muon-B{batch}-lr{s['lr']:g}-m{s['momentum']:g}-aux{s['aux_lr']:g}-nes1-s{SEED}",
                    second=s["momentum"], nesterov=True)
    return dict(base, id=f"k{k}-sgd-B{batch}-lr{s['lr']:g}-m{s['momentum']:g}-s{SEED}", second=s["momentum"])


def setting_of(j):
    return {n: j[n] for n in NAMES[j["optimizer"]]}


def searched(opt, batch):
    """The hyperparameters a column searches, with their ladders."""
    if opt == "sgd" and batch == 64:
        return {"lr": LR_LADDERS["sgd"], "momentum": SGD_MOMENTUM}
    return {"lr": LR_LADDERS[opt]}


def position(values, value):
    for i, v in enumerate(values):
        if math.isclose(v, value, rel_tol=1e-9):
            return i
    raise ValueError(f"{value} is not on the ladder {values}")


def steps_around(ladders, centre):
    """One ladder step below and one above in each searched hyperparameter, the others held."""
    out = []
    for n, values in ladders.items():
        i = position(values, centre[n])
        out += [dict(centre, **{n: values[j]}) for j in (i - 1, i + 1) if 0 <= j < len(values)]
    return out


def outcome(key):
    if key not in _FINAL:
        record = sweep.load(HERE / "outcomes" / (key + ".json"))
        if record is None:
            return None
        _FINAL[key] = record
    return _FINAL[key]


def start(k, opt, batch):
    """(setting, None, None) to start a column from, or (None, stage, reason): stage "waiting" (for the hp sweep
    or for SGD at batch 64) or "blocked" (the hp best's learning rate is not on this sweep's ladder)."""
    if opt in ("adamw", "muon") and (k, opt) in FROZEN_START:
        s = dict(FROZEN_START[(k, opt)])
        if not any(math.isclose(s["lr"], v, rel_tol=1e-9) for v in LR_LADDERS[opt]):
            return None, "blocked", f"FROZEN_START lr {s['lr']:g} is not on LR_LADDERS['{opt}']"
        return s, None, None
    if opt in ("adamw", "muon"):
        state = hp_block(k, opt)
        if state["stage"] != "bracketed":
            return None, "waiting", f"waiting for the hp sweep's kappa {k} {opt} block (stage {state['stage']})"
        b = state["best"]
        if not any(math.isclose(b["lr"], v, rel_tol=1e-9) for v in LR_LADDERS[opt]):
            return None, "blocked", f"the hp sweep's best lr {b['lr']:g} is not on LR_LADDERS['{opt}']: extend it"
        if opt == "adamw":
            return dict(lr=b["lr"], beta1=b["beta1"], beta2=b["second"]), None, None
        return dict(lr=b["lr"], momentum=b["second"], aux_lr=b["aux_lr"]), None, None
    if batch == 64:
        return dict(SGD_START), None, None
    base = column(k, "sgd", 64)
    if base["stage"] == "no learning":       # the user, 2026-12-06 ~23:00: skip it then (fewer updates will not learn)
        return None, "no learning", "not run: SGD did not learn at batch 64"
    if base["stage"] != "bracketed":
        return None, "waiting", f"waiting for SGD at batch 64 (stage {base['stage']})"
    return setting_of(base["best"]), None, None


def column(k, opt, batch):
    """State of one column (cached for the pass): dict(stage, best, missing, ends, issue, tried, source).
    stage: for batch-64 AdamW/Muon the hp sweep's block stage (grid, bracketing, bracketed, edge, blocked);
    otherwise waiting, searching, bracketed, no learning, edge (steps done but the best is at the end of a
    ladder) or blocked (no usable result, or a step failed twice); edge and blocked need a person."""
    if ("column", k, opt, batch) not in _PASS:
        _PASS[("column", k, opt, batch)] = _column(k, opt, batch)
    return _PASS[("column", k, opt, batch)]


def _column(k, opt, batch):
    state = dict(stage=None, best=None, missing=[], ends=[], issue=None, tried=0, source="batch sweep")
    if batch == 64 and opt != "sgd":
        h = hp_block(k, opt)
        return dict(state, stage=h["stage"], best=h["best"], issue=h["issue"], source="hp sweep",
                    tried=sum(hp.outcome(j["id"]) is not None for j in hp.lattice(k, opt)))
    base, stage, reason = start(k, opt, batch)
    if base is None:
        return dict(state, stage=stage, issue=reason)
    ladders = searched(opt, batch)
    names = list(ladders)
    cells = [job(k, opt, batch, dict(base, **dict(zip(names, combo))))
             for combo in itertools.product(*(ladders[n] for n in names))]
    done = [j for j in cells if outcome(j["id"]) is not None]
    scored = [((outcome(j["id"])["validation"], j["lr"], tuple(position(ladders[n], j[n]) for n in names)), j)
              for j in done if usable(outcome(j["id"]))]
    best = min(scored, key=lambda t: t[0])[1] if scored else None
    # the search moves only to a run that learned (2026-12-06 ~23:00): among runs that learned nothing, the lowest
    # error is noise, so the column settles as "no learning" once the steps around its start are done
    learned = best is not None and outcome(best["id"])["validation"] < NO_LEARNING
    centre = setting_of(best) if learned else {n: base[n] for n in NAMES[opt]}
    hood = [job(k, opt, batch, s) for s in [centre] + steps_around(ladders, centre)]
    broken = [j["id"] for j in hood if (outcome(j["id"]) or {}).get("status") == "infrastructure_failure"]
    state.update(tried=len(done), best=best, missing=[j for j in hood if outcome(j["id"]) is None])
    if broken:
        return dict(state, stage="blocked", issue="failed twice: " + ", ".join(broken))
    if state["missing"]:
        return dict(state, stage="searching")
    if best is None:
        return dict(state, stage="blocked", issue="no usable result: every run around the start diverged or failed")
    if outcome(best["id"])["validation"] >= NO_LEARNING:
        return dict(state, stage="no learning",
                    issue=f"best validation NMSE {outcome(best['id'])['validation']:.3f} >= {NO_LEARNING}: settled, not searched")
    ends = [n for n, values in ladders.items() if position(values, best[n]) in (0, len(values) - 1)
            and (opt, n, best[n]) not in NATURAL_ENDS]
    state["ends"] = ends
    if ends:
        return dict(state, stage="edge", issue="best at the end of the ladder in " + ", ".join(ends) + ": extend it")
    return dict(state, stage="bracketed")


def columns():
    """Every column, in scheduling order. Since 2026-12-07 ~02:30 (to finish by Monday morning): SGD at batch 64 for
    every kappa first (SGD at other batches waits for it), then Muon at 128 and 256 (its runs are the longest, about
    2 h, so they start first), then SGD at 128 and 256, then AdamW at 128 and 256. The order decides only when a run
    starts, never which runs a column needs or its result. (2026-12-06 ~23:00 to 2026-12-07 ~02:30: SGD 64, SGD
    128/256, then AdamW/Muon at 128/256.)"""
    out = [(k, "sgd", 64) for k in KAPPAS]
    out += [(k, "muon", b) for k in KAPPAS for b in BATCHES if b != 64]
    out += [(k, "sgd", b) for k in KAPPAS for b in BATCHES if b != 64]
    out += [(k, "adamw", b) for k in KAPPAS for b in BATCHES if b != 64]
    out += [(k, opt, 64) for k in KAPPAS for opt in ("adamw", "muon")]
    return out


def jobs():
    """This sweep's runs listed now that still lack a result (around each column's current centre), in
    scheduling order; finished runs drop off the list."""
    out, seen = [], set()
    for k, opt, b in columns():
        if b == 64 and opt != "sgd":
            continue
        for j in column(k, opt, b)["missing"]:
            if j["id"] not in seen:
                seen.add(j["id"])
                out.append(j)
    return out


def waiting_columns():
    return [(k, opt, b) for k, opt, b in columns() if column(k, opt, b)["stage"] in ("waiting", "grid", "bracketing")]


def announce(gpu, log):
    """Log each column that newly needs a person (edge, blocked) or settled as no learning, once."""
    for k, opt, b in columns():
        s = column(k, opt, b)
        if s["stage"] in ("edge", "blocked", "no learning") and (k, opt, b, s["stage"]) not in gpu["announced"]:
            gpu["announced"].add((k, opt, b, s["stage"]))
            prefix = "note" if s["stage"] == "no learning" else "NEEDS ATTENTION"
            log(f"{prefix} - kappa {k} {opt} batch {b}: {s['issue']}")


def settings(job):
    """The frozen training's settings for a run (as hp-sweep's settings(), plus the batch size and the
    per-prompt schedules)."""
    b, opt = job["batch_size"], job["optimizer"]
    common = dict(sweep.P["common"], seed=SEED, data_seed=10000 + SEED, pool_seed=20000 + SEED,
                  eval_seed=90000 + SEED, test_seed=190000 + SEED, threads=2, gpu_memory_fraction=.16, batch_size=b,
                  curriculum_interval=CURRICULUM_PROMPTS // b, eval_every=EVAL_PROMPTS // b,
                  save_every=SAVE_PROMPTS // b)
    if opt == "adamw":
        common.update(adam_lr=job["lr"], adam_betas=[job["beta1"], job["beta2"]], warmup_updates=0)
    elif opt == "muon":
        common.update(muon_lr=job["lr"], muon_momentum=job["momentum"], auxiliary_lr=job["aux_lr"],
                      muon_nesterov=True)
    else:
        common.update(sgd_lr=job["lr"], sgd_momentum=job["momentum"])
    return common, dict(job, pool_size=0, decay_strength=0, steps=PROMPTS // b)


def install(job):
    """The frozen training module with the hp sweep's wrapper (beta1, warmup, Nesterov) and evaluation in
    chunks of EVAL_CHUNK episodes (evaluation has its own seeded generators, so training is untouched)."""
    train = hp.install_wrapper(job)
    original = train.evaluate

    def evaluate(*args, **kwargs):
        kwargs["batch_size"] = EVAL_CHUNK
        return original(*args, **kwargs)

    train.evaluate = evaluate
    return train


def run_trial(key):
    import torch
    from proposal_study.evaluation import CausalityError

    job = sweep.load(HERE / "runs" / key / "request.json")
    if job is None or job["id"] != key:
        raise SystemExit(f"runs/{key}/request.json is missing or describes another job")
    common, spec = settings(job)
    train = install(job)
    parent = HERE / "runs" / key
    attempt = len(list(parent.glob("attempt-*"))) + 1
    folder = parent / f"attempt-{attempt}"
    folder.mkdir(parents=True)
    record = dict(id=key, attempt=attempt, artifact=str(folder), host=socket.gethostname(),
                  device=torch.cuda.get_device_name(), started_unix=time.time(), job=job,
                  batch_size=common["batch_size"], updates=spec["steps"], evaluation_chunk=EVAL_CHUNK,
                  smoke=SMOKE, mps=os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
    try:
        result = train.run(common, spec, folder, device="cuda", source_digest=sweep.verify_source())
        record.update(result)
        if result["status"] == "completed":
            rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            final = next(r for r in rows if r["kind"] == "validation" and r["step"] == spec["steps"])
            record["validation"] = final["evaluation"]["fresh"]["40"]["nmse"]
            if not math.isfinite(record["validation"]):
                record.update(status="invalid", reason="non-finite validation NMSE")
    except (FloatingPointError, CausalityError) as exc:
        record.update(status="invalid", reason=str(exc))
    record["finished_unix"] = time.time()
    sweep.write(HERE / "outcomes" / (key + ".json"), hp.finite(record))


def my_training_jobs():
    """Training jobs of mine on this host: this sweep's, the hp sweep's and the seed replication's."""
    out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-fc", r"(replicate|hpsweep|batchsweep)\.py trial"],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def hp_job_waiting():
    """True while some hp-sweep job could start but has no claim yet (the hp sweep goes first)."""
    for j in hp.jobs():
        if hp.outcome(j["id"]) is None:
            nxt = hp.HERE / "claims" / f"{j['id']}.try{hp.failures_of(j['id']) + 1}"
            if not nxt.exists():
                return True
    return False


def hp_can_start_here():
    """True while the hp sweep has a job waiting for a slot and room under its own slot limit on this host, so it starts
    one within its next pass; this sweep leaves that slot to it."""
    return hp_job_waiting() and hp.slots() - hp.my_training_jobs() > 0


def slots():
    """GPU slots shared with the hp sweep: this folder's slots-<host> file if present, else the hp sweep's (its
    file or default), so lowering the hp sweep's slots also lowers the combined total."""
    try:
        return int((HERE / f"slots-{HOST}").read_text().split()[0])
    except (FileNotFoundError, ValueError, IndexError):
        return hp.slots()


def hp_unfinished():
    """True while some job the hp sweep lists has no result yet."""
    return any(hp.outcome(j["id"]) is None for j in hp.jobs())


def open_claims():
    """Claims of this sweep, on any host, whose trial has neither written an outcome nor been recorded as failed."""
    out = []
    for path in (HERE / "claims").glob("*.try*"):
        key, n = path.name.rsplit(".try", 1)
        if n.isdigit() and int(n) > failures_of(key) and outcome(key) is None:
            out.append(key)
    return out


def my_batch_trials():
    out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-fc", r"batchsweep\.py trial"],
                         capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def failures_of(key):
    return (sweep.load(HERE / "errors" / (key + ".json")) or {}).get("failures", 0)


def claim(key, failures):
    path = HERE / "claims" / f"{key}.try{failures + 1}"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, f"{HOST} {time.time()}\n".encode())
    os.close(fd)
    return path


def record_failure(key, reason, log, code=None):
    path = HERE / "errors" / (key + ".json")
    failures = failures_of(key) + 1
    sweep.write(path, dict(id=key, failures=failures, exit_code=code, host=HOST, reason=reason))
    log(f"{key}: {reason} (failure {failures})")
    if failures >= 2:
        sweep.write(HERE / "outcomes" / (key + ".json"), dict(id=key, status="infrastructure_failure"))


def alive(pid, key):
    """True if `pid` is a trial of this sweep for `key`."""
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return False
    args = [a for a in args if a]
    return len(args) >= 3 and args[-3].endswith("batchsweep.py") and args[-2:] == ["trial", key]


def reconcile(active, log):
    """A claim of this host whose trial is gone without an outcome (e.g. after a supervisor restart) is a
    failed attempt; another host's claim with no sign of life for 3 hours is reported."""
    for path in (HERE / "claims").glob("*.try*"):
        key, n = path.name.rsplit(".try", 1)
        if not n.isdigit() or key in active or outcome(key) is not None or int(n) <= failures_of(key):
            continue
        fields = path.read_text().split()
        host, pid = (fields[0] if fields else "?"), (int(fields[2]) if len(fields) > 2 else None)
        if host != HOST:
            runs = list((HERE / "runs" / key).glob("attempt-*/*")) or [path]
            quiet = time.time() - max(p.stat().st_mtime for p in runs)
            if quiet > 3 * 3600:
                log(f"NEEDS ATTENTION - {key}: claimed by {host}, nothing written for {quiet / 3600:.1f} h")
            continue
        if pid is not None and alive(pid, key):
            continue                                   # a trial of an earlier supervisor; it writes its outcome
        if pid is None and time.time() - path.stat().st_mtime < 300:
            continue                                   # being started right now
        record_failure(key, "trial gone without an outcome", log)


def describe(j):
    if j is None:
        return "-"
    if j["optimizer"] == "adamw":
        return f"lr {j['lr']:g}, b1 {j['beta1']:g}, b2 {j['second']:g}"
    if j["optimizer"] == "muon":
        return f"lr {j['lr']:g}, m {j['second']:g}, aux {j['aux_lr']:g}"
    return f"lr {j['lr']:g}, m {j['momentum']:g}"


def best_validation(state):
    b = state["best"]
    if b is None:
        return None
    record = hp.outcome(b["id"]) if state["source"] == "hp sweep" else outcome(b["id"])
    return (record or {}).get("validation")


def table():
    _PASS.clear()
    lines = []
    for k in KAPPAS:
        lines.append(f"--- kappa {k}")
        for opt in OPTIMIZERS:
            for b in BATCHES:
                s = column(k, opt, b)
                v = best_validation(s)
                lines.append(f"  {opt:5s} B{b:<4d} {s['stage']:10s} tried {s['tried']:3d}  best {describe(s['best']):34s} "
                             f"{'' if v is None else f'{v:.5f}':8s} {s['issue'] or ''}"
                             + (f" [{len(s['missing'])} to run]" if s["stage"] == "searching" else ""))
    finished = {p.stem for p in (HERE / "outcomes").glob("*.json")}
    waiting = {j["id"] for j in jobs()} - finished
    return "\n".join(lines), len(finished), len(finished) + len(waiting)


def supervise():
    if HOST not in HOSTS:
        raise RuntimeError(f"Run on one of {HOSTS}")
    for sub in ("outcomes", "claims", "errors", "runs"):
        (HERE / sub).mkdir(exist_ok=True)
    global _LOCK
    _LOCK = (HERE / f"supervise-{HOST}.lock").open("a")
    try:
        fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(time.strftime("%m-%d %H:%M:%S"), HOST, "another batch-sweep supervisor runs on this host; exiting",
              flush=True)
        return
    sweep.verify_source()
    active, gpu = {}, dict(held=None, yielded=False, announced=set())
    log = lambda msg: print(time.strftime("%m-%d %H:%M:%S"), HOST, msg, flush=True)
    log(f"supervisor started; {len(jobs())} jobs listed so far; {slots()} slots shared with the hp sweep, which goes first"
        + ("; SMOKE TEST" if SMOKE else ""))
    while True:
        try:
            if supervise_pass(active, gpu, log):
                return
        except (OSError, json.JSONDecodeError) as error:       # a file-system hiccup must not stop the supervisor
            log(f"transient error, retrying in 60 s: {type(error).__name__}: {error}")
            time.sleep(60)
            continue
        time.sleep(30)


def supervise_pass(active, gpu, log):
    """One supervisor pass; True when every column is settled and nothing of this sweep runs anywhere."""
    _PASS.clear()
    if load_hp():
        log("reloaded hpsweep.py (it changed)")
    for key, proc in list(active.items()):
        if proc.poll() is None:
            continue
        del active[key]
        if outcome(key) is None:
            record_failure(key, f"exited with code {proc.returncode} and no outcome", log, proc.returncode)
        else:
            log(f"finished {key}: {outcome(key).get('status')} validation={outcome(key).get('validation')}")
    reconcile(active, log)
    _PASS.clear()                                      # outcomes may have changed above
    announce(gpu, log)
    pending = [j for j in jobs() if outcome(j["id"]) is None]
    if (not pending and not active and not waiting_columns() and not open_claims()
            and my_batch_trials() == 0):
        text, done, total = table()
        (HERE / f"DONE-{HOST}").write_text(text + f"\n{done}/{total}\n")
        log("every column is settled; supervisor exiting")
        return True
    reserve = HP_RESERVE if hp_unfinished() else 0
    free = slots() - reserve - my_training_jobs()
    if free <= 0 or not pending:
        return False
    if hp_can_start_here():
        if not gpu["yielded"]:
            log("yielding: the hp sweep has jobs waiting for a slot")
        gpu["yielded"] = True
        return False
    if gpu["yielded"]:
        log("the hp sweep has no job waiting; starting this sweep's jobs in free slots")
    gpu["yielded"] = False
    others = hp.other_users_on_gpu()
    if others and others != gpu["held"]:
        log(f"holding new jobs: GPU in use by {sorted(others)}")
    if not others and gpu["held"]:
        log("GPU free of other users; resuming")
    gpu["held"] = others or None
    if others:
        return False
    for j in pending:
        if slots() - reserve - my_training_jobs() <= 0 or hp_can_start_here() or hp.other_users_on_gpu():
            break
        key = j["id"]
        if key in active:
            continue
        path = claim(key, failures_of(key))
        if path is None:
            continue
        folder = HERE / "runs" / key
        folder.mkdir(parents=True, exist_ok=True)
        sweep.write(folder / "request.json", j)
        with (folder / "worker.log").open("a") as out:
            active[key] = subprocess.Popen([sys.executable, "-u", __file__, "trial", key],
                                           stdout=out, stderr=subprocess.STDOUT)
        path.write_text(f"{HOST} {time.time()} {active[key].pid}\n")
        log(f"started {key} (batch {j['batch_size']}, PID {active[key].pid}, attempt {path.name.rsplit('.try', 1)[1]})")
        time.sleep(20)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["supervise", "trial", "status"])
    parser.add_argument("trial_id", nargs="?")
    args = parser.parse_args()
    if args.mode == "supervise":
        supervise()
    elif args.mode == "trial":
        run_trial(args.trial_id)
    else:
        text, done, total = table()
        print(text)
        print(f"{done}/{total} listed jobs have a result (steps appear as columns move; waiting columns list none yet)")
