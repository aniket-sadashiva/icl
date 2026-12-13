"""Bracketing the batch-size grid: every hyperparameter of every column's best setting has a value tried
below and above it (one-layer softmax model, CPUs). See studies/softmax-batch-bracket/plan.json.

  python -m icl.softmax_conditioning.batchbracket supervise    start a supervisor on this host
  python -m icl.softmax_conditioning.batchbracket status       progress, best settings and notes
  python -m icl.softmax_conditioning.batchbracket trial <id>   (internal) train one job

A column is one condition, optimizer and batch size. Its settings lie on one ladder per hyperparameter
(plan["ladders"]); every value of the finished grid is on its ladder. The neighbourhood of a setting is
every combination of one ladder step down, the same value, or one step up in each hyperparameter: 27
settings for Adam and Muon, 9 for SGD, fewer at a ladder's end. For each column:
  1. the centre is the best tuning-seed setting so far: highest learned fraction averaged over the first
     plan["score_examples"] training prompts (over the whole run, plan["training"]["examples"] prompts, for
     the columns plan["whole_run_score"] lists), diverged runs ineligible, ties to the lower learning rate and
     then to the lower ladder positions. A column with no usable result yet starts from the best setting of
     the column plan["start_from"] names (same condition and optimizer, another batch size);
  2. every untried setting in the centre's neighbourhood is a tuning job;
  3. once the centre's neighbourhood is complete, nothing near the best can beat it: the column is
     bracketed, and its best setting is retrained on the confirmation seeds. Two exceptions: a best at
     the end of a ladder (natural limits aside: momentum 0 and plan["limits"]) has no value tried on one
     side, so it is reported for a
     person to extend the ladder and is not confirmed; and while a tuning run of the column from an
     earlier neighbourhood is still running (it could still win), the column waits for it.
When a neighbour beats the centre, it becomes the centre and its own neighbourhood is filled in.

The finished batch grid's runs count as done. prior.json (written by bracket_prior.py from the merged grid)
holds their outcomes and scores, and a supervisor refuses to start unless their source hash is the one new
runs carry: the same model, data, optimizers, training settings and batchtrain code. Claims, attempts,
crash recovery, the CPU check, the host partition and the per-host results folders merged at the end work
as in icl.softmax_conditioning.batchgrid.
"""
import argparse
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from icl.softmax_conditioning import queue as q

STUDY = q.STUDY
REAL_PLAN = (STUDY / "studies/softmax-batch-bracket/plan.json").resolve()
PLAN_PATH = Path(os.environ.get("ICL_BRACKET_PLAN", REAL_PLAN)).resolve()
PLAN = json.loads(PLAN_PATH.read_text())
# Results folder: ICL_BRACKET_ROOT, else this host's local folder (the shared root only receives the merge).
ROOT = Path(os.environ.get("ICL_BRACKET_ROOT", PLAN.get("local_root", PLAN["root"]))).resolve()
q.ROOT = ROOT                      # claims and failures of this study live under ROOT (queue functions)
PRIOR_PATH = (STUDY / PLAN["prior"]).resolve()
PRIOR = json.loads(PRIOR_PATH.read_text()) if PRIOR_PATH.exists() else dict(source=None, runs={})
OPTIMIZERS = ("muon", "adam", "sgd")
SHORT = {"beta1": "b1_", "beta2": "b2_", "momentum": "m", "aux_lr": "aux"}     # as in batchgrid: same job ids
BASE_MS = {"muon": 85.0, "adam": 8.0, "sgd": 8.0}   # CPU cost per update that does not grow with the batch and
PROMPT_MS = 0.68                                    # per prompt, fitted to the finished grid's run times; ordering only
EXIT_ATTENTION = 3                 # supervisor or trial stopped on purpose: a person must look before a restart
_blocks = os.environ.get("ICL_BRACKET_BLOCKS")
BLOCKS = set(_blocks.split(",")) if _blocks else (set(PLAN["partition"][q.HOST]) if q.HOST in PLAN.get("partition", {}) else None)
_FINAL = {}        # key -> outcome, once written (outcomes are never rewritten)
_SCORES = {}       # (key, window) -> score of a finished run (its metrics no longer change)


def clear_cache():
    """Forget cached outcomes and scores (tests rewrite files; production never does)."""
    _FINAL.clear()
    _SCORES.clear()


def name(kappa, opt, batch):
    return f"k{kappa:g}-{opt}-B{batch}"


def columns():
    return [(k, opt, b) for k in PLAN["conditions"] for opt in OPTIMIZERS for b in PLAN["batch_sizes"]]


def mine(kappa, opt, batch):
    """True if this host owns the column: its tuning jobs and its confirmations."""
    return BLOCKS is None or name(kappa, opt, batch) in BLOCKS


# ---- jobs -----------------------------------------------------------------------------------

def job(kappa, opt, setting, seed, stage):
    """A tuning or confirmation job, field for field the job batchgrid.job makes for the same setting."""
    s = {k: int(v) if k == "batch_size" else float(f"{v:.6g}") for k, v in setting.items()}
    T = PLAN["training"]
    batch = s["batch_size"]
    steps = T["examples"] // batch
    if steps * batch != T["examples"]:
        raise ValueError(f"{T['examples']} prompts are not a whole number of batches of {batch}")
    if steps > T["data_stride"] + 1:
        raise ValueError(f"batch {batch} needs {steps} updates; seeds would share training prompts beyond "
                         f"data_stride + 1 = {T['data_stride'] + 1}")
    extras = "".join(f"-{SHORT[k]}{s[k]:g}" for k in PLAN["ladders"][opt] if k != "lr")
    return dict(id=f"k{kappa:g}-{opt}-lr{s['lr']:g}{extras}-B{batch}-s{seed}", kappa=float(kappa), rotate=False,
                optimizer=opt, seed=seed, stage=stage, steps=steps, data_stride=T["data_stride"], eval=T["eval"],
                threads=T["threads"], probe=stage == "confirm", loss_log=stage != "tune",
                final_tests=stage != "tune", **s)


def setting_of(j):
    """The hyperparameters of a job, batch size excluded."""
    return {k: j[k] for k in PLAN["ladders"][j["optimizer"]]}


def position(values, value):
    for i, v in enumerate(values):
        if math.isclose(v, value, rel_tol=1e-9, abs_tol=1e-15):
            return i
    raise ValueError(f"{value} is not on the ladder {values}")


def neighbourhood(opt, centre):
    """Every combination of one ladder step down, the same value, or one step up in each hyperparameter."""
    names = list(PLAN["ladders"][opt])
    axes = []
    for n in names:
        values = PLAN["ladders"][opt][n]
        i = position(values, centre[n])
        axes.append([values[j] for j in (i - 1, i, i + 1) if 0 <= j < len(values)])
    return [dict(zip(names, combo)) for combo in itertools.product(*axes)]


def lattice(kappa, opt, batch):
    """Tuning jobs for every ladder combination of a column (the settings it could ever try)."""
    ladders = PLAN["ladders"][opt]
    names = list(ladders)
    return [job(kappa, opt, dict(zip(names, combo), batch_size=batch), PLAN["tune_seed"], "tune")
            for combo in itertools.product(*(ladders[n] for n in names))]


# ---- results: this study's runs, then the finished grid's -----------------------------------

def read_outcome(key):
    """This study's own outcome of a run (under ROOT, whatever another module set queue.ROOT to), or None."""
    path = ROOT / "outcomes" / f"{key}.json"
    return json.loads(path.read_text()) if path.exists() else None


def outcome(key):
    """This study's outcome of a run, else the finished grid's (prior.json), else None."""
    if key not in _FINAL:
        record = read_outcome(key)
        if record is None:
            return PRIOR["runs"].get(key)
        _FINAL[key] = record
    return _FINAL[key]


def metrics(key, until=None):
    """Evaluation rows of one of this study's runs; with `until`, only rows up to that many training prompts."""
    path = ROOT / "runs" / key / "metrics.jsonl"
    rows = []
    if path.exists():
        for line in path.open():
            row = json.loads(line)
            if until is not None and row.get("examples", 0) > until:
                break
            rows.append(row)
    return rows


def score(rows, window=None):
    """Learned fraction averaged over the first `window` training prompts (trapezoid); None if not reached.
    The same computation as batchgrid.score."""
    window = window or PLAN["score_examples"]
    rows = [r for r in rows if "learned_fraction" in r and r["examples"] <= window]
    if len(rows) < 2 or rows[0]["examples"] != 0 or rows[-1]["examples"] != window:
        return None
    area = sum((b["examples"] - a["examples"]) * (a["learned_fraction"] + b["learned_fraction"]) / 2
               for a, b in zip(rows, rows[1:]))
    return area / window


def window(kappa, opt):
    """Training prompts a column's score averages over: the whole run for the columns plan["whole_run_score"]
    lists (SGD at kappa = 1, whose settings all score about 0 over the first score_examples prompts because it
    learns only later), else plan["score_examples"]."""
    whole = [kappa, opt] in PLAN.get("whole_run_score", [])
    return PLAN["training"]["examples"] if whole else PLAN["score_examples"]


def finished_score(key, window=None):
    """Score of a finished run over `window` training prompts (default plan["score_examples"]): the prior's
    for the finished grid ("score", or "score_whole" over the whole run), else from this study's metrics
    (cached once known; None, e.g. from a briefly unreadable file, is not cached)."""
    window = window or PLAN["score_examples"]
    if (key, window) in _SCORES:
        return _SCORES[(key, window)]
    if read_outcome(key) is None and key in PRIOR["runs"]:
        field = {PLAN["score_examples"]: "score", PLAN["training"]["examples"]: "score_whole"}.get(window)
        value = PRIOR["runs"][key].get(field) if field else None
    else:
        value = score(metrics(key, until=window), window)
    if value is not None:
        _SCORES[(key, window)] = value
    return value


def usable(record, j):
    return (record or {}).get("status") == "completed" and record.get("steps") == j["steps"]


def rank(j, value):
    """Sort key of a candidate: higher score, then lower learning rate, then lower ladder positions."""
    ladders = PLAN["ladders"][j["optimizer"]]
    return (value, -j["lr"], tuple(-position(ladders[n], j[n]) for n in ladders))


def best_of(cells, results=None):
    """The best usable job among `cells` (one column's), each scored over its column's window, or None."""
    results = results or {}
    scored = []
    for j in cells:
        record = results.get(j["id"], outcome(j["id"]))
        if usable(record, j):
            span = window(j["kappa"], j["optimizer"])
            if j["id"] in results:
                value = results[j["id"]].get("score" if span == PLAN["score_examples"] else "score_whole")
            else:
                value = finished_score(j["id"], span)
            if value is not None:
                scored.append((rank(j, value), j))
    return max(scored, key=lambda t: t[0])[1] if scored else None


def start(kappa, opt, batch):
    """Starting centre of a column with no usable result: the finished grid's best setting of the column
    plan["start_from"] names (prior results only, so every host computes the same start)."""
    source = PLAN.get("start_from", {}).get(str(batch))
    if source is None:
        return None
    prior_only = {j["id"]: PRIOR["runs"][j["id"]] for j in lattice(kappa, opt, source) if j["id"] in PRIOR["runs"]}
    best = best_of([j for j in lattice(kappa, opt, source) if j["id"] in prior_only], prior_only)
    return setting_of(best) if best else None


def column(kappa, opt, batch, running=frozenset()):
    """Search state of one column: dict(best, centre, missing, bracketed, issue, waiting, tried).
    `running`: ids of runs started here that have no outcome yet (open claims)."""
    everything = lattice(kappa, opt, batch)
    cells = [j for j in everything if outcome(j["id"]) is not None]
    best = best_of(cells)
    centre = setting_of(best) if best else start(kappa, opt, batch)
    state = dict(best=best, centre=centre, missing=[], bracketed=None, issue=None, waiting=[], tried=len(cells))
    if centre is None:
        state["issue"] = "no result and no starting setting"
        return state
    hood = [job(kappa, opt, dict(c, batch_size=batch), PLAN["tune_seed"], "tune") for c in neighbourhood(opt, centre)]
    broken = [j["id"] for j in hood if (outcome(j["id"]) or {}).get("status") == "infrastructure_failure"]
    state["missing"] = [j for j in hood if outcome(j["id"]) is None]
    if broken:
        state["issue"] = "infrastructure failure: " + ", ".join(broken)
    elif best is None and not state["missing"]:
        state["issue"] = "no usable setting (every run diverged)"
    elif best is not None and not state["missing"]:
        ends = ladder_ends(best)
        state["waiting"] = sorted(running & {j["id"] for j in everything})
        if ends:
            state["issue"] = f"best at the end of the ladder in {', '.join(ends)}: extend the ladder"
        elif not state["waiting"]:
            state["bracketed"] = best
    return state


def confirmations(kappa, opt, batch, chosen):
    return [job(kappa, opt, dict(setting_of(chosen), batch_size=batch), seed, "confirm")
            for seed in PLAN["confirm_seeds"]]


def ladder_ends(j):
    """Hyperparameters whose best value is at the end of its ladder. Natural limits are not ends: momentum 0
    (no momentum) and the values plan["limits"] lists per optimizer, e.g. Adam's beta1 0 and its highest beta2
    (the beta2 -> 1 limit). A ladder of one value is a hyperparameter that is not searched."""
    ladders = PLAN["ladders"][j["optimizer"]]
    limits = PLAN.get("limits", {}).get(j["optimizer"], {})

    def natural(n):
        return (n == "momentum" and j[n] == 0) or any(
            math.isclose(j[n], v, rel_tol=1e-9, abs_tol=1e-15) for v in limits.get(n, []))
    return [n for n, values in ladders.items() if len(values) > 1
            and position(values, j[n]) in (0, len(values) - 1) and not natural(n)]


def cost(j):
    """Rough CPU time of a run, for ordering only: Muon's orthogonalization costs the same at any batch size."""
    return j["steps"] * (BASE_MS[j["optimizer"]] + PROMPT_MS * j["batch_size"])


def running_here():
    """Ids of runs claimed under ROOT that have neither an outcome nor a recorded failure."""
    return {key for key, _, _ in q.open_claims()}


def jobs(running=None):
    """This host's confirmations and neighbourhood jobs, slowest first so they do not finish last."""
    running = running_here() if running is None else running
    out = []
    for kappa, opt, batch in columns():
        if not mine(kappa, opt, batch):
            continue
        state = column(kappa, opt, batch, running)
        if state["bracketed"] is not None:
            out += confirmations(kappa, opt, batch, state["bracketed"])
        else:
            out += state["missing"]
    return sorted(out, key=lambda j: (-cost(j), j["stage"] != "confirm", j["id"]))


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


def real_roots():
    """The study's own results folders (resolved only when a supervisor starts: /scratch can be slow)."""
    real = json.loads(REAL_PLAN.read_text()) if REAL_PLAN.exists() else {}
    return {Path(real[k]).resolve() for k in ("root", "local_root") if k in real}


def check_environment():
    """A plan other than the study's own must never write into the study's results folders."""
    if PLAN_PATH != REAL_PLAN and ROOT in real_roots():
        attention("a smoke-test plan must use its own results folder (its root or ICL_BRACKET_ROOT)")


def check_prior(expected):
    """The finished grid's runs must come from the code and training settings new runs use, and their
    scores must average over the same number of training prompts."""
    if not PRIOR["runs"]:
        attention(f"no finished-grid results in {PRIOR_PATH}; write it with bracket_prior.py")
    if PRIOR.get("source") != expected:
        attention(f"the finished grid's runs carry source {str(PRIOR.get('source'))[:12]}, new runs would carry "
                  f"{expected[:12]}: their scores are not comparable")
    if PRIOR.get("score_examples") != PLAN["score_examples"]:
        attention(f"the finished grid's scores average over {PRIOR.get('score_examples')} prompts, this plan's over "
                  f"{PLAN['score_examples']}")
    if PLAN.get("whole_run_score"):
        lacking = [k for k, e in PRIOR["runs"].items() if e.get("score") is not None and e.get("score_whole") is None]
        if lacking or PRIOR.get("whole_examples") != PLAN["training"]["examples"]:
            attention(f"the finished grid lacks whole-run scores over {PLAN['training']['examples']} prompts "
                      f"({len(lacking)} runs without one); rewrite prior.json with bracket_prior.py")


def read_json(path, tries=10):
    """Read a JSON file another process may have just created (retry while it is still empty)."""
    for _ in range(tries):
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, FileNotFoundError):
            time.sleep(1)
    return json.loads(path.read_text())


def create_once(path, value):
    """Create `path` holding `value` if nobody has yet; return what the file holds."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return read_json(path)
    os.write(fd, json.dumps(value).encode())
    os.close(fd)
    return value


def fingerprint(expected):
    """Same keys as batchgrid's, so batch_merge can merge this study's host folders too."""
    return dict(source=expected, grid=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                plan=hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest(),
                prior=hashlib.sha256(json.dumps(PRIOR, sort_keys=True).encode()).hexdigest())


def check_fingerprint(expected):
    """The first supervisor on a results folder records code, plan and prior in ROOT/source.json."""
    mine_ = fingerprint(expected)
    first = create_once(ROOT / "source.json", dict(mine_, host=q.HOST, time=time.time()))
    differ = [k for k in mine_ if first.get(k) != mine_[k]]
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
    """This host must draw the same CPU prompts as the finished grid's hosts and run the same torch build;
    device-cpu.json also records the CPU instruction set, which batch_merge compares across hosts."""
    code = ("import hashlib, torch; from icl.softmax_conditioning import core; "
            "z = core.prompts(2048, 40, 20, 290501, 'cpu', 100.0)[0]; "
            "print(hashlib.sha256(z.numpy().tobytes()).hexdigest(), torch.__version__, "
            "torch.backends.cpu.get_cpu_capability())")
    check = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(STUDY),
                           timeout=900)
    if check.returncode != 0:
        raise SystemExit(f"CPU check failed on {q.HOST}:\n{check.stderr[-2000:]}")
    digest, version, capability = check.stdout.strip().split("\n")[-1].split()
    if PRIOR.get("device_prompt_sha256") not in (None, digest):
        attention(f"{q.HOST} draws different CPU prompts from the finished grid's hosts")
    if PRIOR.get("torch") not in (None, version):
        attention(f"{q.HOST} runs torch {version}; the finished grid ran torch {PRIOR['torch']}")
    mine_ = dict(device="cpu", prompt_sha256=digest, torch=version, cpu_capability=capability)
    first = create_once(ROOT / "device-cpu.json", dict(mine_, host=q.HOST))
    differ = [k for k in mine_ if first.get(k) != mine_[k]]
    if differ:
        attention(f"{q.HOST}'s {', '.join(differ)} differ from {first.get('host')}'s (ROOT/device-cpu.json)")


# ---- supervisor and trials ------------------------------------------------------------------

def supervise():
    q.ROOT = ROOT
    if q.HOST not in PLAN["hosts"]:
        attention(f"run on one of {PLAN['hosts']}")
    check_environment()
    for sub in ("outcomes", "claims", "runs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    from icl.softmax_conditioning import batchtrain       # imports torch
    expected = batchtrain.identity(PLAN["training"])
    check_prior(expected)
    check_fingerprint(expected)
    check_outcomes(expected)
    lock = open(f"/tmp/softmax-batch-bracket-supervisor-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        attention(f"another bracketing supervisor is already running on {q.HOST}")
    slots = int(os.environ.get("ICL_BRACKET_SLOTS", PLAN["slots"][q.HOST]))
    threads = str(PLAN["training"]["threads"])
    env = dict(os.environ, PYTHONPATH=str(STUDY / "src"), OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               ICL_BRACKET_PLAN=str(PLAN_PATH), ICL_BRACKET_ROOT=str(ROOT))
    log = lambda msg: print(time.strftime("%m-%d %H:%M:%S"), q.HOST, msg, flush=True)
    check_cpu(env)
    log(f"bracketing supervisor started; code {STUDY}; source {expected[:12]}; {len(PRIOR['runs'])} finished-grid "
        f"runs; up to {slots} runs of {threads} threads; columns {sorted(BLOCKS) if BLOCKS else 'all'}; "
        f"results in {ROOT}")
    active, recent_failures = {}, []
    while True:
        try:
            done = step(active, recent_failures, slots, env, expected, log)
        except (OSError, json.JSONDecodeError) as error:      # a file-system hiccup must not stop the supervisor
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
        result = read_outcome(key)
        if result is not None:
            log(f"finished {key}: {result['status']} in {result.get('seconds', 0) / 60:.1f} min")
        elif proc.returncode == EXIT_ATTENTION:
            attention(f"{key} refused to run (see runs/{key}/worker.log); not counted as a failed attempt yet")
        else:
            q.fail(key, path, f"exited with code {proc.returncode} and no outcome", log)
            recent_failures.append(time.time())
            recent_failures[:] = [t for t in recent_failures if time.time() - t < 300]
            if len(recent_failures) >= 8:
                attention("8 trials failed within 5 minutes; stopped launching so the queue is not used up")
    live_here = q.reconcile(log)
    opened = running_here()
    listed = jobs(opened)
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
            proc = subprocess.Popen([sys.executable, "-u", "-m", "icl.softmax_conditioning.batchbracket", "trial",
                                     j["id"]], stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(STUDY),
                                    start_new_session=True)
        q.write_json(path, dict(host=q.HOST, pid=proc.pid, started=time.time()))
        active[j["id"]] = (proc, path)
        log(f"started {j['id']} (PID {proc.pid}, attempt {path.name.rsplit('.try', 1)[1]})")
        time.sleep(0.5)
    return False


def run_trial(key):
    from icl.softmax_conditioning import batchtrain
    q.ROOT = ROOT
    j = trial_job(key)
    mine_ = batchtrain.identity(PLAN["training"])
    if mine_ != j["source"]:
        print(f"this host's code ({mine_[:12]}) differs from the supervisor's ({j['source'][:12]})", flush=True)
        sys.exit(EXIT_ATTENTION)
    record = batchtrain.train(j, ROOT / "runs" / key, device="cpu")
    record["job"] = j
    q.write_json(ROOT / "outcomes" / f"{key}.json", record)


def problems():
    out = []
    running = running_here()
    for kappa, opt, batch in columns():
        if not mine(kappa, opt, batch):
            continue
        state = column(kappa, opt, batch, running)
        if state["issue"]:
            out.append(f"{name(kappa, opt, batch)}: {state['issue']}")
        elif state["bracketed"] is not None:
            for c in confirmations(kappa, opt, batch, state["bracketed"]):
                status_ = (outcome(c["id"]) or {}).get("status")
                if status_ in ("infrastructure_failure", "diverged"):
                    out.append(f"{c['id']}: {status_}")
    return out


def describe(j):
    return ", ".join(f"{n}={j[n]:g}" for n in PLAN["ladders"][j["optimizer"]])


def status():
    lines = []
    running = running_here()
    for kappa, opt, batch in columns():
        if not mine(kappa, opt, batch):
            continue
        state = column(kappa, opt, batch, running)
        line = f"{name(kappa, opt, batch):18s} tried {state['tried']:3d}"
        if state["best"] is not None:
            span = window(kappa, opt)
            line += (f" | best {describe(state['best'])} score {finished_score(state['best']['id'], span):.4f}"
                     + (" (whole run)" if span != PLAN["score_examples"] else ""))
        if state["bracketed"] is not None:
            conf = confirmations(kappa, opt, batch, state["bracketed"])
            got = sum(outcome(c["id"]) is not None for c in conf)
            line += f" | bracketed, confirmations {got}/{len(conf)}"
        elif state["waiting"]:
            line += f" | neighbourhood complete; waiting for {len(state['waiting'])} earlier tuning runs still running"
        else:
            line += f" | searching: {len(state['missing'])} neighbours to try"
        if state["issue"]:
            line += f"   [{state['issue']}]"
        lines.append(line)
    listed = jobs(running)
    done = sum(outcome(j["id"]) is not None for j in listed)
    total = len(listed)
    return "\n".join(lines) + f"\n{done}/{total} listed jobs have results (the list grows as neighbourhoods move)"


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
