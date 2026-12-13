"""Hyperparameter grid with batch size at an equal number of training prompts, then confirmation and
Nandan's dimension and context-length sweeps (one-layer softmax model, CPUs). See the plan.

  python -m icl.softmax_conditioning.batchgrid supervise    start a supervisor on this host
  python -m icl.softmax_conditioning.batchgrid status       progress and selected settings
  python -m icl.softmax_conditioning.batchgrid trial <id>   (internal) train one job

Stages, all listed by jobs():
  tune     every setting of each optimizer's grid, batch size included, on the tuning seed, for every
           condition. Every run sees plan["training"]["examples"] prompts: batch B trains examples/B updates.
  confirm  per (condition, optimizer) the setting with the highest learned fraction averaged over the
           first plan["score_examples"] prompts, retrained on the confirmation seeds.
  scaling  Nandan's (d, N) axes at kappa = 1 with the kappa = 1 selections, on the scaling seeds; listed
           once all three kappa = 1 selections are final.
Evaluations happen at the same numbers of prompts for every batch size (batchtrain.schedule). The
supervisor hands each trial its job in runs/<id>/job.json, including the source hash the trial must
match. Claims, crash recovery and attempt limits come from icl.softmax_conditioning.queue.
"""
import argparse
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from icl.softmax_conditioning import queue as q

STUDY = q.STUDY
REAL_PLAN = (STUDY / "studies/softmax-batch-grid/plan.json").resolve()
REAL_ROOT = Path(json.loads(REAL_PLAN.read_text())["root"]).resolve() if REAL_PLAN.exists() else None
PLAN_PATH = Path(os.environ.get("ICL_BATCH_PLAN", REAL_PLAN)).resolve()
PLAN = json.loads(PLAN_PATH.read_text())
DEFAULT_ROOT = Path(PLAN["root"])
ROOT = Path(os.environ.get("ICL_BATCH_ROOT", DEFAULT_ROOT)).resolve()
q.ROOT = ROOT                      # claims, failures and outcomes of this study live under ROOT
OPTIMIZERS = ("muon", "adam", "sgd")
SHORT = {"beta1": "b1_", "beta2": "b2_", "momentum": "m", "aux_lr": "aux"}
BASE_MS = {"muon": 280.0, "adam": 2.0, "sgd": 1.0}   # rough CPU cost per update that does not grow with the batch
PROMPT_MS = 0.18                                     # rough CPU cost per 41-token prompt; both for ordering only
EXIT_ATTENTION = 3                 # supervisor or trial stopped on purpose: a person must look before a restart
_blocks = os.environ.get("ICL_BATCH_BLOCKS")
BLOCKS = set(_blocks.split(",")) if _blocks else (set(PLAN["partition"][q.HOST]) if q.HOST in PLAN.get("partition", {}) else None)


def mine(kappa, opt):
    """True if this host owns the (condition, optimizer) block: its tuning grid and its confirmations."""
    return BLOCKS is None or f"k{kappa:g}-{opt}" in BLOCKS


def sweeps_mine():
    return BLOCKS is None or "scaling" in BLOCKS
_FINAL = {}        # key -> outcome, once written (outcomes are never rewritten)
_SCORES = {}       # key -> score of a finished run (its metrics no longer change)


def clear_cache():
    """Forget cached outcomes and scores (tests rewrite files; production never does)."""
    _FINAL.clear()
    _SCORES.clear()


def outcome(key):
    if key not in _FINAL:
        record = q.outcome(key)
        if record is None:
            return None
        _FINAL[key] = record
    return _FINAL[key]


def source():
    """The source hash every outcome of this study must carry (computed without importing torch here)."""
    from icl.softmax_conditioning import batchtrain   # imports torch; only called where a run's hash is needed
    return batchtrain.identity(PLAN["training"])


# ---- jobs -----------------------------------------------------------------------------------

def settings(opt):
    """The grid for one optimizer with batch size added, learning rate outermost, batch size innermost."""
    grid = dict(PLAN["grids"][opt], batch_size=PLAN["batch_sizes"])
    keys = [k for k in grid if k != "lr"]
    for lr in grid["lr"]:
        for values in itertools.product(*(grid[k] for k in keys)):
            yield dict(lr=lr, **dict(zip(keys, values)))


def job(kappa, opt, setting, seed, stage, d=None, n=None):
    s = {k: int(v) if k == "batch_size" else float(f"{v:.6g}") for k, v in setting.items()}
    T = PLAN["training"]
    batch = s["batch_size"]
    extras = "".join(f"-{SHORT[k]}{s[k]:g}" for k in PLAN["grids"][opt] if k != "lr")
    shape = f"d{d}-N{n}-" if d is not None else f"k{kappa:g}-"
    j = dict(id=f"{shape}{opt}-lr{s['lr']:g}{extras}-B{batch}-s{seed}", kappa=float(kappa), rotate=False,
             optimizer=opt, seed=seed, stage=stage, steps=T["examples"] // batch, data_stride=T["data_stride"],
             eval=T["scaling_eval"] if stage == "scaling" else T["eval"], threads=T["threads"],
             probe=stage == "confirm", loss_log=stage != "tune", final_tests=stage != "tune", **s)
    if d is not None:
        j.update(d=d, N=n, heldout_contexts=sorted({c for c in PLAN["scaling"]["heldout_contexts"] + [n] if c <= n}))
    return j


def setting_of(j):
    return {k: j[k] for k in list(PLAN["grids"][j["optimizer"]]) + ["batch_size"]}


def tuning(kappa, opt):
    return [job(kappa, opt, s, PLAN["tune_seed"], "tune") for s in settings(opt)]


def metrics(key, until=None):
    """Evaluation rows of a run; with `until`, only rows up to that many training prompts."""
    path = ROOT / "runs" / key / "metrics.jsonl"
    rows = []
    if path.exists():
        for line in path.open():
            row = json.loads(line)
            if until is not None and row.get("examples", 0) > until:
                break
            rows.append(row)
    return rows


def finished_score(key):
    """Score of a finished run, cached once known (None, e.g. from a briefly unreadable file, is not cached)."""
    if key in _SCORES:
        return _SCORES[key]
    value = score(metrics(key, until=PLAN["score_examples"]))
    if value is not None:
        _SCORES[key] = value
    return value


def usable(record, j):
    return (record or {}).get("status") == "completed" and record.get("steps") == j["steps"]


def score(rows, window=None):
    """Learned fraction averaged over the first `window` training prompts (trapezoid); None if not reached."""
    window = window or PLAN["score_examples"]
    rows = [r for r in rows if "learned_fraction" in r and r["examples"] <= window]
    if len(rows) < 2 or rows[0]["examples"] != 0 or rows[-1]["examples"] != window:
        return None
    area = sum((b["examples"] - a["examples"]) * (a["learned_fraction"] + b["learned_fraction"]) / 2
               for a, b in zip(rows, rows[1:]))
    return area / window


def winner(kappa, opt):
    """(job, None) once the grid is complete, else (None, reason or None)."""
    grid = tuning(kappa, opt)
    outs = [outcome(j["id"]) for j in grid]
    broken = [j["id"] for j, o in zip(grid, outs) if (o or {}).get("status") == "infrastructure_failure"]
    if broken:
        return None, "infrastructure failure: " + ", ".join(broken)
    if any(o is None for o in outs):
        return None, None
    scored = [(finished_score(j["id"]), i, j) for i, (j, o) in enumerate(zip(grid, outs)) if usable(o, j)]
    scored = [t for t in scored if t[0] is not None]
    if not scored:
        return None, "no usable setting (every run diverged)"
    return max(scored, key=lambda t: (t[0], -t[2]["lr"], -t[1]))[2], None


def confirmations(kappa, opt, chosen=None):
    chosen = chosen or winner(kappa, opt)[0]
    if chosen is None:
        return []
    return [job(kappa, opt, setting_of(chosen), seed, "confirm") for seed in PLAN["confirm_seeds"]]


def scaling_jobs(chosen=None):
    """Nandan's axes with the kappa = 1 selections; empty until all three are final."""
    sc = PLAN["scaling"]
    chosen = chosen or {opt: winner(sc["kappa"], opt)[0] for opt in OPTIMIZERS}
    if any(w is None for w in chosen.values()):
        return []
    out = [job(sc["kappa"], opt, setting_of(chosen[opt]), seed, "scaling", d=d, n=n)
           for d, n in (tuple(a) for a in sc["axes"]) for opt in OPTIMIZERS for seed in sc["seeds"]]
    return sorted(out, key=lambda j: (-cost(j), j["id"]))


def cost(j):
    """Rough CPU time of a run, for ordering only: Muon's orthogonalization costs the same at any batch size."""
    tokens = (j.get("N", 40) + 1) / 41
    return j["steps"] * (BASE_MS[j["optimizer"]] + PROMPT_MS * j["batch_size"] * tokens)


def jobs():
    """Confirmations first, then the sweeps, then tuning: kappa = 1 first (the sweeps wait for it), and within a
    condition the slowest runs (most updates, costliest optimizer) first so they do not finish last."""
    chosen = {(k, opt): winner(k, opt)[0] for k in PLAN["conditions"] for opt in OPTIMIZERS if mine(k, opt)}
    confirm = [j for (k, opt), w in chosen.items() if w is not None for j in confirmations(k, opt, w)]
    sk = PLAN["scaling"]["kappa"]
    sweep = scaling_jobs({opt: chosen.get((sk, opt)) for opt in OPTIMIZERS}) if sweeps_mine() else []
    order = {k: i for i, k in enumerate(sorted(PLAN["conditions"]))}
    tune = sorted((j for k in PLAN["conditions"] for opt in OPTIMIZERS if mine(k, opt) for j in tuning(k, opt)),
                  key=lambda j: (order[j["kappa"]], -cost(j), j["id"]))
    return sorted(confirm, key=lambda j: -cost(j)) + sweep + tune


def trial_job(key):
    """The job the supervisor handed over in runs/<key>/job.json."""
    j = json.loads((ROOT / "runs" / key / "job.json").read_text())
    if j["id"] != key:
        raise SystemExit(f"runs/{key}/job.json describes {j['id']}")
    return j


# ---- checks ---------------------------------------------------------------------------------

def attention(message):
    """Stop on purpose with EXIT_ATTENTION, which the launch loop does not restart."""
    print(time.strftime("%m-%d %H:%M:%S"), q.HOST, "NEEDS ATTENTION -", message, flush=True)
    sys.exit(EXIT_ATTENTION)


def check_environment():
    """A plan other than the study's own must never write into the study's results folder."""
    if PLAN_PATH != REAL_PLAN and REAL_ROOT is not None and ROOT == REAL_ROOT:
        attention("a smoke-test plan must use its own results folder (its root or ICL_BATCH_ROOT)")


def read_json(path, tries=10):
    """Read a JSON file another host may have just created (retry while it is still empty)."""
    for _ in range(tries):
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            time.sleep(1)
    return json.loads(path.read_text())


def create_once(path, value):
    """Create `path` holding `value` if no host has yet; return what the file holds."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return read_json(path)
    os.write(fd, json.dumps(value).encode())
    os.close(fd)
    return value


def fingerprint(expected):
    return dict(source=expected, grid=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                plan=hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest())


def check_fingerprint(expected):
    """Every host must run the same code and plan: the first supervisor records them in ROOT/source.json."""
    mine = fingerprint(expected)
    first = create_once(ROOT / "source.json", dict(mine, host=q.HOST, time=time.time()))
    differ = [k for k in mine if first.get(k) != mine[k]]
    if differ:
        attention(f"this host's {', '.join(differ)} differ from {first.get('host')}'s (ROOT/source.json); "
                  "update the code on every host, or remove source.json on purpose")


def check_outcomes(expected):
    foreign = []
    for p in (ROOT / "outcomes").glob("*.json"):
        o = read_json(p)
        if o.get("source") != expected and not (o.get("status") == "infrastructure_failure" and o.get("source") == q.SOURCE):
            foreign.append(p.stem)
    if foreign:
        attention(f"{len(foreign)} outcomes come from another code or plan version (e.g. {sorted(foreign)[0]})")


def check_cpu(env):
    """Every host must draw the same CPU prompts as the first one (same torch build and generator)."""
    code = ("import hashlib; from icl.softmax_conditioning import core; "
            "z = core.prompts(2048, 40, 20, 290501, 'cpu', 100.0)[0]; "
            "print(hashlib.sha256(z.numpy().tobytes()).hexdigest())")
    check = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(STUDY),
                           timeout=900)
    if check.returncode != 0:
        raise SystemExit(f"CPU check failed on {q.HOST}:\n{check.stderr[-2000:]}")
    digest = check.stdout.strip().split("\n")[-1].strip()
    first = create_once(ROOT / "device-cpu.json", dict(device="cpu", prompt_sha256=digest, host=q.HOST))
    if first["prompt_sha256"] != digest:
        attention(f"{q.HOST} draws different CPU prompts from {first['host']}")


# ---- supervisor and trials ------------------------------------------------------------------

def supervise():
    if q.HOST not in PLAN["hosts"]:
        attention(f"run on one of {PLAN['hosts']}")
    check_environment()
    for sub in ("outcomes", "claims", "runs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    expected = source()
    check_fingerprint(expected)
    check_outcomes(expected)
    lock = open(f"/tmp/softmax-batch-supervisor-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        attention(f"another batch-grid supervisor is already running on {q.HOST}")
    if sweeps_mine() and not all(mine(PLAN["scaling"]["kappa"], opt) for opt in OPTIMIZERS):
        attention("this host runs the sweeps but not all three kappa = 1 blocks they depend on")
    slots = int(os.environ.get("ICL_BATCH_SLOTS", PLAN["slots"][q.HOST]))
    threads = str(PLAN["training"]["threads"])
    env = dict(os.environ, PYTHONPATH=str(STUDY / "src"), OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               ICL_BATCH_PLAN=str(PLAN_PATH), ICL_BATCH_ROOT=str(ROOT))
    log = lambda msg: print(time.strftime("%m-%d %H:%M:%S"), q.HOST, msg, flush=True)
    check_cpu(env)
    log(f"batch-grid supervisor started; code {STUDY}; source {expected[:12]}; up to {slots} runs of {threads} "
        f"threads; blocks {sorted(BLOCKS) if BLOCKS else 'all'}; results in {ROOT}")
    active, recent_failures = {}, []
    while True:
        try:
            done = step(active, recent_failures, slots, env, expected, log)
        except (OSError, json.JSONDecodeError) as error:      # an NFS hiccup must not stop the supervisor
            log(f"transient error, retrying in 30 s: {type(error).__name__}: {error}")
            time.sleep(30)
            continue
        if done:
            return 0
        time.sleep(15)


def step(active, recent_failures, slots, env, expected, log):
    """One supervisor pass; True when every listed job has a result and nothing runs here."""
    for key, (proc, path) in list(active.items()):
        if proc.poll() is None:
            continue
        del active[key]
        result = q.outcome(key)
        if result is not None:
            log(f"finished {key}: {result['status']} validation={result.get('validation')} "
                f"in {result.get('seconds', 0) / 60:.1f} min")
        elif proc.returncode == EXIT_ATTENTION:
            attention(f"{key} refused to run (see runs/{key}/worker.log); not counted as a failed attempt yet")
        else:
            q.fail(key, path, f"exited with code {proc.returncode} and no outcome", log)
            recent_failures.append(time.time())
            recent_failures[:] = [t for t in recent_failures if time.time() - t < 300]
            if len(recent_failures) >= 8:
                attention("8 trials failed within 5 minutes; stopped launching so the queue is not used up")
    live_here = q.reconcile(log)
    opened = {key for key, _, _ in q.open_claims()}
    listed = jobs()
    missing = [j for j in listed if outcome(j["id"]) is None]
    if not missing and not live_here:
        for issue in problems():
            log(f"NEEDS ATTENTION - {issue}")
        log("every listed job has a result; supervisor exiting")
        return True
    startable = [j for j in missing if j["id"] not in opened]
    for j in startable[:max(slots - len(live_here), 0)]:
        path = q.claim(j["id"])
        if path is None:
            continue
        folder = ROOT / "runs" / j["id"]
        folder.mkdir(parents=True, exist_ok=True)
        q.write_json(folder / "job.json", dict(j, source=expected))
        with (folder / "worker.log").open("a") as out:
            proc = subprocess.Popen([sys.executable, "-u", "-m", "icl.softmax_conditioning.batchgrid", "trial",
                                     j["id"]], stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(STUDY),
                                    start_new_session=True)
        q.write_json(path, dict(host=q.HOST, pid=proc.pid, started=time.time()))
        active[j["id"]] = (proc, path)
        log(f"started {j['id']} (PID {proc.pid}, attempt {path.name.rsplit('.try', 1)[1]})")
        time.sleep(0.5)
    return False


def run_trial(key):
    from icl.softmax_conditioning import batchtrain
    j = trial_job(key)
    mine = batchtrain.identity(PLAN["training"])
    if mine != j["source"]:
        print(f"this host's code ({mine[:12]}) differs from the supervisor's ({j['source'][:12]})", flush=True)
        sys.exit(EXIT_ATTENTION)
    record = batchtrain.train(j, ROOT / "runs" / key, device="cpu")
    record["job"] = j
    q.write_json(ROOT / "outcomes" / f"{key}.json", record)


def problems():
    out = []
    for k in PLAN["conditions"]:
        for opt in OPTIMIZERS:
            if not mine(k, opt):
                continue
            w, issue = winner(k, opt)
            if issue:
                out.append(f"k{k:g} {opt}: {issue}")
            elif w is not None:
                edges = [name for name, values in dict(PLAN["grids"][opt], batch_size=PLAN["batch_sizes"]).items()
                         if len(values) > 1 and w[name] in (min(values), max(values))
                         and not (name == "momentum" and w[name] == 0)]
                if edges:
                    out.append(f"k{k:g} {opt}: selection at the edge of the grid in {', '.join(edges)}")
    for j in jobs():
        status_ = (outcome(j["id"]) or {}).get("status")
        if j["stage"] != "tune" and status_ in ("infrastructure_failure", "diverged"):
            out.append(f"{j['id']}: {status_}")
    return out


def status():
    lines = []
    for k in PLAN["conditions"]:
        for opt in OPTIMIZERS:
            if not mine(k, opt):
                continue
            grid = tuning(k, opt)
            done = sum(outcome(j["id"]) is not None for j in grid)
            w, issue = winner(k, opt)
            line = f"k{k:<4g}{opt:5s} grid {done}/{len(grid)}"
            if w is not None:
                conf = confirmations(k, opt, w)
                line += (" | " + ", ".join(f"{n}={w[n]:g}" for n in setting_of(w))
                         + f" | score {finished_score(w['id']):.4f} | confirmations "
                         + f"{sum(outcome(c['id']) is not None for c in conf)}/{len(conf)}")
            if issue:
                line += f"   [{issue}]"
            lines.append(line)
    if sweeps_mine():
        sweep = scaling_jobs()
        lines.append(f"sweeps: {sum(outcome(j['id']) is not None for j in sweep)}/{len(sweep)}"
                     + ("" if sweep else " (waiting for the kappa = 1 selections)"))
    listed = jobs()
    return "\n".join(lines) + f"\n{sum(outcome(j['id']) is not None for j in listed)}/{len(listed)} listed jobs have results"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["supervise", "status", "trial"])
    parser.add_argument("key", nargs="?")
    args = parser.parse_args()
    if args.command == "supervise":
        sys.exit(supervise())
    elif args.command == "status":
        print(status())
        for issue in problems():
            print("NOTE:", issue)
    else:
        run_trial(args.key)
