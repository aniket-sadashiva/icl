"""Queue for the conditioning study: one supervisor per GPU host, shared claims on scratch.

  python -m icl.softmax_conditioning.queue supervise    start a supervisor on this host
  python -m icl.softmax_conditioning.queue status       print the current tables
  python -m icl.softmax_conditioning.queue trial <id>   (internal) train one job

Jobs: a learning-rate sweep per (condition, optimizer) on the sweep seed, one boundary rate
if the best is at an end of the grid, then the selected rate on the confirmation seeds.

Each attempt at a job is an O_EXCL claim file `claims/<id>.try<N>` holding the host and PID;
claim files are never removed or reused. An attempt that can no longer finish (its process is
gone, or for the other host its files have not changed for STALE_SECONDS) gets a marker
`claims/<id>.try<N>.failed`, and the job becomes claimable as attempt N+1.
After `max_attempts` failed attempts the job is marked `infrastructure_failure` and its block
selects nothing until a person clears it. A supervisor never starts a job while another
user's process is on its GPU, and counts every live trial on its host (including ones left by
an earlier supervisor) toward the limit of `concurrency_per_gpu`.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from icl.softmax_conditioning.identity import source_identity

STUDY = Path(__file__).resolve().parents[3]
PLAN = json.loads((STUDY / "studies/softmax-conditioning/plan.json").read_text())
DEFAULT_ROOT = STUDY / "artifacts/softmax-conditioning"
ROOT = Path(os.environ.get("ICL_COND_ROOT", DEFAULT_ROOT))
HOSTS = ("armada", "armada-fpga")
HOST = socket.gethostname().split(".")[0]
OPTIMIZERS = ("muon", "adam", "sgd")
STALE_SECONDS = 15 * 60
SOURCE = source_identity()


def conditions():
    return [(c["kappa"], c["rotate"]) for c in PLAN["conditions"]]


def tag(kappa, rotate):
    return f"k{kappa}" + ("r" if rotate else "")


def job(kappa, rotate, opt, lr, seed, stage):
    lr = float(f"{lr:.6g}")
    return dict(id=f"{tag(kappa, rotate)}-{opt}-lr{lr:g}-s{seed}", kappa=kappa, rotate=rotate, optimizer=opt,
                lr=lr, seed=seed, stage=stage)


def outcome(key):
    path = ROOT / "outcomes" / f"{key}.json"
    return json.loads(path.read_text()) if path.exists() else None


def write_json(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def outward(lr, up):
    """The next rate beyond the end of a 1-3-10 grid."""
    exponent = math.floor(math.log10(lr) + 1e-9)
    mantissa = round(lr / 10 ** exponent)
    if up:
        return (3 if mantissa == 1 else 10) * 10 ** exponent
    return (1 if mantissa == 3 else 0.3) * 10 ** exponent


def planned_steps():
    """12,000 for the study; a smoke-test root may use ICL_COND_STEPS (refused for the real root)."""
    return int(os.environ.get("ICL_COND_STEPS", PLAN["steps"]))


def usable(record):
    return (record or {}).get("status") == "completed" and record.get("steps") == planned_steps()


def select(jobs):
    """Lowest final validation MSE/d among completed runs; ties go to the lower rate."""
    ok = [(outcome(j["id"])["validation"], j["lr"], j) for j in jobs if usable(outcome(j["id"]))]
    return min(ok, key=lambda t: t[:2])[2] if ok else None


def block(kappa, rotate, opt):
    """(jobs, selected job or None, problem or None) for one condition and optimizer."""
    grid = PLAN["learning_rates"][opt]
    jobs = [job(kappa, rotate, opt, lr, PLAN["sweep_seed"], "sweep") for lr in grid]

    def problem():
        broken = [j["id"] for j in jobs if (outcome(j["id"]) or {}).get("status") == "infrastructure_failure"]
        if broken:
            return "infrastructure failure: " + ", ".join(broken)
        return None

    if any(outcome(j["id"]) is None for j in jobs):
        return jobs, None, problem()
    best = select(jobs)
    if best is not None and best["lr"] in (min(grid), max(grid)):
        extra = job(kappa, rotate, opt, outward(best["lr"], best["lr"] == max(grid)), PLAN["sweep_seed"], "boundary")
        jobs.append(extra)
        if outcome(extra["id"]) is None:
            return jobs, None, problem()
        best = select(jobs)
    if problem():
        return jobs, None, problem()
    if best is None:
        return jobs, None, "no usable rate (every run diverged)"
    return jobs, best, None


def jobs():
    """Confirmations first (they appear as blocks finish), then boundary rates, then the sweep."""
    confirm, boundary, sweep = [], [], []
    for kappa, rotate in conditions():
        for opt in OPTIMIZERS:
            block_jobs, best, _ = block(kappa, rotate, opt)
            for j in block_jobs:
                (boundary if j["stage"] == "boundary" else sweep).append(j)
            if best is not None:
                confirm += [job(kappa, rotate, opt, best["lr"], seed, "confirm") for seed in PLAN["confirm_seeds"]]
    return confirm + boundary + sweep


def problems():
    out = []
    for kappa, rotate in conditions():
        for opt in OPTIMIZERS:
            _, _, issue = block(kappa, rotate, opt)
            if issue and issue.startswith(("infrastructure", "no usable")):
                out.append(f"{tag(kappa, rotate)} {opt}: {issue}")
    return out


# ---- claims ---------------------------------------------------------------------------------

def attempts(key):
    """Claim files of every attempt at `key` (never removed or reused)."""
    return sorted(p for p in (ROOT / "claims").glob(f"{key}.try*") if not p.name.endswith(".failed"))


def has_failed(path):
    return path.with_name(path.name + ".failed").exists()


def failures(key):
    return sum(has_failed(p) for p in attempts(key))


def open_claims():
    """(key, path, info) for attempts that have neither an outcome nor a recorded failure."""
    out = []
    for path in (ROOT / "claims").glob("*.try*"):
        if path.name.startswith(".") or path.name.endswith(".failed") or has_failed(path):
            continue                     # dot-names are another host's write_json temporaries
        key = path.name.rsplit(".try", 1)[0]
        if outcome(key) is not None:
            continue
        try:
            info = json.loads(path.read_text() or "{}")
        except (json.JSONDecodeError, FileNotFoundError):
            info = {}
        out.append((key, path, info))
    return out


def pid_alive(pid, key):
    """True only if `pid` is a live trial process for this job (guards against PID reuse)."""
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError):
        return False
    return "softmax_conditioning." in cmd and f" {key}" in cmd


def heartbeat(key, path):
    """Latest modification time among the claim and the run's progress files (0 if none can be read)."""
    times = [0.0]
    for f in [path] + [ROOT / "runs" / key / name for name in ("metrics.jsonl", "worker.log", "heartbeat")]:
        try:
            times.append(f.stat().st_mtime)
        except FileNotFoundError:
            pass
    return max(times)


def fail(key, path, reason, log):
    """Record that one attempt cannot finish; after max_attempts the job is an infrastructure failure."""
    try:
        fd = os.open(path.with_name(path.name + ".failed"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:            # another supervisor recorded it first
        return
    os.write(fd, json.dumps(dict(host=HOST, reason=reason, time=time.time())).encode())
    os.close(fd)
    log(f"{key}: attempt {path.name.rsplit('.try', 1)[1]} failed ({reason})")
    if failures(key) >= PLAN["max_attempts"] and outcome(key) is None:
        write_json(ROOT / "outcomes" / f"{key}.json", dict(id=key, status="infrastructure_failure", source=SOURCE))
        log(f"{key}: {PLAN['max_attempts']} failed attempts; marked infrastructure_failure, its block will wait")


def reconcile(log, now=None):
    """Fail attempts that can no longer finish; return the keys of live trials on this host."""
    now = time.time() if now is None else now
    live_here = []
    for key, path, info in open_claims():
        if info.get("host") == HOST:
            alive = pid_alive(info["pid"], key) if "pid" in info else now - path.stat().st_mtime < 120
            reason = "its process is gone"
        else:
            alive = now - heartbeat(key, path) < STALE_SECONDS
            reason = f"no progress from {info.get('host', 'an unknown host')} for {STALE_SECONDS // 60} minutes"
        if alive:
            if info.get("host") == HOST:
                live_here.append(key)
        else:
            fail(key, path, reason, log)
    return live_here


def claim(key):
    """Create the next attempt's claim file; None if an attempt is open or another supervisor got there first."""
    existing = attempts(key)
    if any(not has_failed(p) for p in existing):
        return None
    path = ROOT / "claims" / f"{key}.try{len(existing) + 1}"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, json.dumps(dict(host=HOST, started=time.time())).encode())
    os.close(fd)
    return path


# ---- checks ---------------------------------------------------------------------------------

def check_environment():
    if os.environ.get("ICL_COND_STEPS") and ROOT.resolve() == DEFAULT_ROOT.resolve():
        raise SystemExit("ICL_COND_STEPS is only for smoke tests: set ICL_COND_ROOT to a scratch folder")


def check_outcomes():
    foreign = sorted(p.stem for p in (ROOT / "outcomes").glob("*.json")
                     if json.loads(p.read_text()).get("source") != SOURCE)
    if foreign:
        raise SystemExit(f"{len(foreign)} outcomes come from another code or plan version (e.g. {foreign[0]}); "
                         "use a new ICL_COND_ROOT or remove them deliberately")


def check_device(env):
    """The GPU must be the planned model and must generate the same prompts as the other host."""
    code = ("import hashlib, torch; from icl.softmax_conditioning import core; "
            "z = core.prompts(2048, 40, 20, 290501, 'cuda', 100.0)[0]; "
            "print(torch.cuda.get_device_name()); print(hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest())")
    check = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(STUDY),
                           timeout=300)
    if check.returncode != 0:
        raise SystemExit(f"device check failed on {HOST}:\n{check.stderr[-2000:]}")
    name, digest = [line.strip() for line in check.stdout.strip().split("\n")[-2:]]
    if name != PLAN["device"]:
        raise SystemExit(f"{HOST} has {name}, the plan expects {PLAN['device']}")
    reference = ROOT / "device.json"
    if not reference.exists():
        write_json(reference, dict(device=name, prompt_sha256=digest, host=HOST))
    elif json.loads(reference.read_text())["prompt_sha256"] != digest:
        raise SystemExit(f"{HOST} generates different CUDA prompts from {json.loads(reference.read_text())['host']}")
    return name


def other_users_on_gpu():
    try:
        pids = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return {"nvidia-smi unavailable"}
    users = set()
    for pid in pids:
        row = subprocess.run(["ps", "-o", "uid=,user=", "-p", pid], capture_output=True, text=True).stdout.split()
        if len(row) >= 2 and int(row[0]) != os.getuid():
            users.add(row[1])
    return users


# ---- supervisor -----------------------------------------------------------------------------

def supervise():
    if HOST not in HOSTS:
        raise RuntimeError(f"Run on one of {HOSTS}")
    check_environment()
    for sub in ("outcomes", "claims", "runs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    check_outcomes()
    lock = open(f"/tmp/softmax-conditioning-supervisor-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another supervisor is already running on {HOST}") from None
    slots = PLAN["concurrency_per_gpu"]
    env = dict(os.environ, PYTHONPATH=str(STUDY / "src"), CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="0")
    log = lambda msg: print(time.strftime("%m-%d %H:%M:%S"), HOST, msg, flush=True)
    log(f"supervisor started on {check_device(env)}; up to {slots} runs on this GPU; results in {ROOT}")
    active, held = {}, None
    while True:
        for key, (proc, path) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[key]
            result = outcome(key)
            if result is None:
                fail(key, path, f"exited with code {proc.returncode} and no outcome", log)
            else:
                log(f"finished {key}: {result['status']} validation={result.get('validation')}")
        live_here = reconcile(log)
        opened = {key for key, _, _ in open_claims()}
        missing = [j for j in jobs() if outcome(j["id"]) is None]
        if not missing and not live_here:
            for issue in problems():
                log(f"NEEDS ATTENTION - {issue}")
            log("every listed job has a result; supervisor exiting")
            return
        startable = [j for j in missing if j["id"] not in opened]
        free = slots - len(live_here)
        others = other_users_on_gpu() if free > 0 and startable else set()
        if others and others != held:
            log(f"holding new jobs: GPU in use by {sorted(others)}")
        if not others and held:
            log("GPU free of other users; resuming")
        held = others or None
        if not others:
            for j in startable[:max(free, 0)]:
                path = claim(j["id"])
                if path is None:
                    continue
                folder = ROOT / "runs" / j["id"]
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / "worker.log").open("a") as out:
                    proc = subprocess.Popen([sys.executable, "-u", "-m", "icl.softmax_conditioning.queue", "trial", j["id"]],
                                            stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(STUDY),
                                            start_new_session=True)
                write_json(path, dict(host=HOST, pid=proc.pid, started=time.time()))
                active[j["id"]] = (proc, path)
                log(f"started {j['id']} (PID {proc.pid}, attempt {path.name.rsplit('.try', 1)[1]})")
                time.sleep(3)
        time.sleep(10)


def run_trial(key):
    check_environment()
    from icl.softmax_conditioning.core import train
    j = next(x for x in jobs() if x["id"] == key)
    folder = ROOT / "runs" / key
    folder.mkdir(parents=True, exist_ok=True)
    record = train(j, folder)
    record["job"] = j
    write_json(ROOT / "outcomes" / f"{key}.json", record)


def status():
    lines = []
    for kappa, rotate in conditions():
        for opt in OPTIMIZERS:
            block_jobs, best, issue = block(kappa, rotate, opt)
            cells = []
            for j in block_jobs:
                o = outcome(j["id"])
                value = "..." if o is None else f"{o['validation']:.4f}" if "validation" in o else o["status"]
                cells.append(f"{j['lr']:g}:{value}")
            label = f"{tag(kappa, rotate):5s} {opt:4s}  "
            lines.append(label + "  ".join(cells) + (f"   -> lr {best['lr']:g}" if best else "")
                         + (f"   [{issue}]" if issue else ""))
            if best:
                conf = [outcome(job(kappa, rotate, opt, best["lr"], s, "confirm")["id"]) for s in PLAN["confirm_seeds"]]
                lines.append(" " * len(label) + "confirm seeds: " + "  ".join(
                    "..." if c is None else f"{c['validation']:.4f}" if "validation" in c else c["status"] for c in conf))
    listed = jobs()
    done = sum(outcome(j["id"]) is not None for j in listed)
    return "\n".join(lines) + f"\n{done}/{len(listed)} listed jobs have results (confirmations appear as sweeps finish)"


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
