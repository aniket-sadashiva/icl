"""Hyperparameter grid with fine-resolution, direction-by-direction learning (one-layer softmax model).

  python -m icl.softmax_conditioning.grid supervise    start a supervisor on this host
  python -m icl.softmax_conditioning.grid status       print progress and winners
  python -m icl.softmax_conditioning.grid trial <id>   (internal) train one job

Phase 1 trains every setting of each optimizer's grid on the tuning seed, for every condition.
Each condition must run entirely on one device: CUDA and CPU draw different prompts from the same
seed, so a supervisor only starts jobs of the conditions in ICL_GRID_CONDITIONS (default: all).
ICL_GRID_DEVICE=cpu runs trials on the CPU (hosts armada1-3), ICL_GRID_SLOTS sets the number of
concurrent trials.
Phase 2 picks two winners per (condition, optimizer) - the fastest and the most accurate (see
the plan) - and retrains each on the confirmation seeds. Model, data and evaluation come from
icl.softmax_conditioning.core; claim handling, crash recovery and GPU etiquette from
icl.softmax_conditioning.queue, pointed at this study's results folder.
"""
import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from icl.softmax_conditioning import queue as q

STUDY = q.STUDY
GRID = json.loads(Path(os.environ.get("ICL_GRID_PLAN", STUDY / "studies/softmax-conditioning-grid/plan.json")).read_text())
DEFAULT_ROOT = STUDY / "artifacts/softmax-conditioning-grid"
ROOT = Path(os.environ.get("ICL_GRID_ROOT", DEFAULT_ROOT))
q.ROOT = ROOT                     # claims, failures and outcomes of this study live under ROOT
OPTIMIZERS = ("muon", "adam", "sgd")
SHORT = {"beta1": "b1_", "beta2": "b2_", "momentum": "m", "aux_lr": "aux"}
DEVICE = os.environ.get("ICL_GRID_DEVICE", "cuda")
ALLOWED = {t for t in os.environ.get("ICL_GRID_CONDITIONS", "").split(",") if t}
CPU_HOSTS = ("armada1", "armada2", "armada3")


def allowed(j):
    """True if this supervisor may run job j (whole conditions are pinned to one device)."""
    return not ALLOWED or q.tag(j["kappa"], j["rotate"]) in ALLOWED


def conditions():
    return [(c["kappa"], c["rotate"]) for c in GRID["conditions"]]


def settings(opt):
    grid = GRID["grids"][opt]
    keys = [k for k in grid if k != "lr"]
    for lr in grid["lr"]:
        for values in itertools.product(*(grid[k] for k in keys)):
            yield dict(lr=lr, **dict(zip(keys, values)))


def job(kappa, rotate, opt, setting, seed, stage):
    s = {k: float(f"{v:.6g}") for k, v in setting.items()}
    extras = "-".join(f"{SHORT[k]}{s[k]:g}" for k in GRID["grids"][opt] if k != "lr")
    key = f"{q.tag(kappa, rotate)}-{opt}-lr{s['lr']:g}" + (f"-{extras}" if extras else "") + f"-s{seed}"
    return dict(id=key, kappa=kappa, rotate=rotate, optimizer=opt, seed=seed, stage=stage,
                fine_until=GRID["fine_until"], fine_every=GRID["fine_every"], **s)


def setting_of(j):
    return {k: j[k] for k in GRID["grids"][j["optimizer"]]}


def tuning(kappa, rotate, opt):
    return [job(kappa, rotate, opt, s, GRID["tune_seed"], "tune") for s in settings(opt)]


def metrics(key):
    path = ROOT / "runs" / key / "metrics.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def fast_score(key):
    """0.7 x time-average learned fraction + 0.3 x final value, over updates 0..fine_until."""
    rows = [r for r in metrics(key) if "learned_fraction" in r and r["step"] <= GRID["fine_until"]]
    if len(rows) < 2:
        return None
    area = sum((b["step"] - a["step"]) * (a["learned_fraction"] + b["learned_fraction"]) / 2 for a, b in zip(rows, rows[1:]))
    return 0.7 * area / rows[-1]["step"] + 0.3 * rows[-1]["learned_fraction"]


def winners(kappa, rotate, opt):
    """({"fast": job, "accurate": job}, None) once the grid is complete, else (None, reason)."""
    jobs = tuning(kappa, rotate, opt)
    outs = [q.outcome(j["id"]) for j in jobs]
    broken = [j["id"] for j, o in zip(jobs, outs) if (o or {}).get("status") == "infrastructure_failure"]
    if broken:
        return None, "infrastructure failure: " + ", ".join(broken)
    if any(o is None for o in outs):
        return None, None
    order = {j["id"]: i for i, j in enumerate(jobs)}
    ok = [(j, o) for j, o in zip(jobs, outs) if q.usable(o)]
    scored = [(fast_score(j["id"]), j) for j, _ in ok]
    scored = [(s, j) for s, j in scored if s is not None]
    if not ok or not scored:
        return None, "no usable setting (every run diverged)"
    fast = max(scored, key=lambda t: (t[0], -t[1]["lr"], -order[t[1]["id"]]))[1]
    accurate = min(ok, key=lambda t: (t[1]["validation"], t[0]["lr"], order[t[0]["id"]]))[0]
    return dict(fast=fast, accurate=accurate), None


def confirmations(kappa, rotate, opt):
    chosen, _ = winners(kappa, rotate, opt)
    if chosen is None:
        return []
    out, seen = [], set()
    for criterion in ("fast", "accurate"):
        for seed in GRID["confirm_seeds"]:
            j = job(kappa, rotate, opt, setting_of(chosen[criterion]), seed, "confirm")
            if j["id"] not in seen:
                seen.add(j["id"])
                out.append(j)
    return out


def jobs():
    """Confirmations first (they appear as grids finish), then every grid setting."""
    confirm, tune = [], []
    for kappa, rotate in conditions():
        for opt in OPTIMIZERS:
            tune += tuning(kappa, rotate, opt)
            confirm += confirmations(kappa, rotate, opt)
    return confirm + tune


def problems():
    out = []
    for kappa, rotate in conditions():
        for opt in OPTIMIZERS:
            _, issue = winners(kappa, rotate, opt)
            if issue:
                out.append(f"{q.tag(kappa, rotate)} {opt}: {issue}")
    return out


def check_environment():
    if os.environ.get("ICL_COND_STEPS") and ROOT.resolve() == DEFAULT_ROOT.resolve():
        raise SystemExit("ICL_COND_STEPS is only for smoke tests: set ICL_GRID_ROOT to a scratch folder")


def check_cpu(env):
    """Every CPU host must draw the same prompts (same torch build, same CPU generator)."""
    code = ("import hashlib; from icl.softmax_conditioning import core; "
            "z = core.prompts(2048, 40, 20, 290501, 'cpu', 100.0)[0]; "
            "print(hashlib.sha256(z.numpy().tobytes()).hexdigest())")
    check = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(STUDY), timeout=300)
    if check.returncode != 0:
        raise SystemExit(f"CPU check failed on {q.HOST}:\n{check.stderr[-2000:]}")
    digest = check.stdout.strip().split("\n")[-1].strip()
    reference = ROOT / "device-cpu.json"
    if not reference.exists():
        q.write_json(reference, dict(device="cpu", prompt_sha256=digest, host=q.HOST))
    elif json.loads(reference.read_text())["prompt_sha256"] != digest:
        raise SystemExit(f"{q.HOST} draws different CPU prompts from {json.loads(reference.read_text())['host']}")
    return "CPU"


def supervise():
    hosts = CPU_HOSTS if DEVICE == "cpu" else q.HOSTS
    if q.HOST not in hosts:
        raise RuntimeError(f"Run on one of {hosts} for device {DEVICE}")
    check_environment()
    for sub in ("outcomes", "claims", "runs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    q.check_outcomes()
    lock = open(f"/tmp/softmax-conditioning-supervisor-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another supervisor is already running on {q.HOST}") from None
    slots = int(os.environ.get("ICL_GRID_SLOTS", q.PLAN["concurrency_per_gpu"]))
    env = dict(os.environ, PYTHONPATH=str(STUDY / "src"), CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="" if DEVICE == "cpu" else "0", ICL_GRID_DEVICE=DEVICE)
    log = lambda msg: print(time.strftime("%m-%d %H:%M:%S"), q.HOST, msg, flush=True)
    where = check_cpu(env) if DEVICE == "cpu" else q.check_device(env)
    log(f"grid supervisor started on {where}; conditions {sorted(ALLOWED) or 'all'}; up to {slots} runs; results in {ROOT}")
    active, held = {}, None
    while True:
        for key, (proc, path) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[key]
            result = q.outcome(key)
            if result is None:
                q.fail(key, path, f"exited with code {proc.returncode} and no outcome", log)
            else:
                log(f"finished {key}: {result['status']} validation={result.get('validation')}")
        live_here = q.reconcile(log)
        opened = {key for key, _, _ in q.open_claims()}
        listed = [j for j in jobs() if allowed(j)]
        missing = [j for j in listed if q.outcome(j["id"]) is None]
        if not missing and not live_here:
            for issue in problems():
                log(f"NEEDS ATTENTION - {issue}")
            log("every listed job has a result; supervisor exiting")
            return
        startable = [j for j in missing if j["id"] not in opened]
        free = slots - len(live_here)
        others = q.other_users_on_gpu() if DEVICE != "cpu" and free > 0 and startable else set()
        if others and others != held:
            log(f"holding new jobs: GPU in use by {sorted(others)}")
        if not others and held:
            log("GPU free of other users; resuming")
        held = others or None
        if not others:
            for j in startable[:max(free, 0)]:
                path = q.claim(j["id"])
                if path is None:
                    continue
                folder = ROOT / "runs" / j["id"]
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("a") as out:
                    proc = subprocess.Popen([sys.executable, "-u", "-m", "icl.softmax_conditioning.grid", "trial", j["id"]],
                                            stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(STUDY),
                                            start_new_session=True)
                q.write_json(path, dict(host=q.HOST, pid=proc.pid, started=time.time()))
                active[j["id"]] = (proc, path)
                log(f"started {j['id']} (PID {proc.pid}, attempt {path.name.rsplit('.try', 1)[1]})")
                time.sleep(1 if DEVICE == "cpu" else 3)
        time.sleep(10)


def run_trial(key):
    check_environment()
    from icl.softmax_conditioning.core import train
    j = next(x for x in jobs() if x["id"] == key)
    folder = ROOT / "runs" / key
    folder.mkdir(parents=True, exist_ok=True)
    record = train(j, folder, device=DEVICE)
    record["job"] = j
    q.write_json(ROOT / "outcomes" / f"{key}.json", record)


def status():
    lines = []
    for kappa, rotate in conditions():
        for opt in OPTIMIZERS:
            grid = tuning(kappa, rotate, opt)
            done = sum(q.outcome(j["id"]) is not None for j in grid)
            chosen, issue = winners(kappa, rotate, opt)
            line = f"{q.tag(kappa, rotate):5s} {opt:4s} grid {done}/{len(grid)}"
            if chosen:
                for criterion in ("fast", "accurate"):
                    w = chosen[criterion]
                    line += f" | {criterion}: " + ", ".join(f"{k}={w[k]:g}" for k in GRID["grids"][opt])
                conf = confirmations(kappa, rotate, opt)
                line += f" | confirmations {sum(q.outcome(c['id']) is not None for c in conf)}/{len(conf)}"
            if issue:
                line += f"   [{issue}]"
            lines.append(line)
    listed = jobs()
    return "\n".join(lines) + f"\n{sum(q.outcome(j['id']) is not None for j in listed)}/{len(listed)} listed jobs have results"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["supervise", "status", "trial"])
    parser.add_argument("trial_id", nargs="?")
    args = parser.parse_args()
    if args.mode == "supervise":
        supervise()
    elif args.mode == "trial":
        run_trial(args.trial_id)
    else:
        print(status())
