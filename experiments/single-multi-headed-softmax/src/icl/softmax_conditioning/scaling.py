"""Nandan's dimension and context-length axes at kappa = 1, rerun with our tuned settings (see the plan).

  python -m icl.softmax_conditioning.scaling supervise    start the supervisor on this host (GPU)
  python -m icl.softmax_conditioning.scaling status       progress
  python -m icl.softmax_conditioning.scaling trial <id>   (internal) train one job

Every run evaluates every 10 updates for all 12,000 updates, saves the training loss of every update
(train_loss.npy) and model and optimizer state every 1,000 updates (checkpoints/), so
icl.softmax_conditioning.replay can regenerate any stretch at every update. Nandan's seeds and GPU model:
each run starts from the same weights and sees the same data as his run of that seed, and the Adam runs,
whose settings equal his, must reproduce his runs. The supervisor hands each trial its job in
runs/<id>/job.json. Claims, crash recovery and GPU etiquette come from icl.softmax_conditioning.queue.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from icl.softmax_conditioning import queue as q

STUDY = q.STUDY
PLAN = json.loads(Path(os.environ.get("ICL_SCALING_PLAN", STUDY / "studies/softmax-scaling/plan.json")).read_text())
DEFAULT_ROOT = STUDY / "artifacts/softmax-scaling"
ROOT = Path(os.environ.get("ICL_SCALING_ROOT", DEFAULT_ROOT))
q.ROOT = ROOT                     # claims, failures and outcomes of this study live under ROOT
OPTIMIZERS = ("muon", "adam", "sgd")
assert PLAN["steps"] == q.PLAN["steps"], "the outcome check (queue.usable) counts the base plan's steps"


def job(d, n, opt, seed):
    return dict(id=f"d{d}-N{n}-{opt}-s{seed}", kappa=float(PLAN["kappa"]), rotate=False, optimizer=opt, seed=seed,
                d=d, N=n, stage="scaling", fine_until=PLAN["steps"], fine_every=PLAN["eval_every"], loss_log=True,
                checkpoint_every=PLAN["checkpoint_every"],
                heldout_contexts=sorted({c for c in PLAN["heldout_contexts"] + [n] if c <= n}), **PLAN["settings"][opt])


def jobs():
    """Every run; the largest prompts first, so the slowest runs do not finish last."""
    axes = sorted((tuple(a) for a in PLAN["axes"]), key=lambda a: (-(a[0] + 1) * (a[1] + 1), a))
    return [job(d, n, opt, seed) for d, n in axes for opt in OPTIMIZERS for seed in PLAN["seeds"]]


def trial_job(key):
    """The job the supervisor handed over in runs/<key>/job.json."""
    j = json.loads((ROOT / "runs" / key / "job.json").read_text())
    if j["id"] != key:
        raise SystemExit(f"runs/{key}/job.json describes {j['id']}")
    return j


def check_environment():
    if os.environ.get("ICL_COND_STEPS") and ROOT.resolve() == DEFAULT_ROOT.resolve():
        raise SystemExit("ICL_COND_STEPS is only for smoke tests: set ICL_SCALING_ROOT to a scratch folder")


def supervise():
    if q.HOST not in q.HOSTS:
        raise RuntimeError(f"Run on one of {q.HOSTS}")
    check_environment()
    for sub in ("outcomes", "claims", "runs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    q.check_outcomes()
    lock = open(f"/tmp/softmax-scaling-supervisor-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another scaling supervisor is already running on {q.HOST}") from None
    slots = int(os.environ.get("ICL_SCALING_SLOTS", PLAN["concurrency"]))
    env = dict(os.environ, PYTHONPATH=str(STUDY / "src"), CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="0")
    log = lambda msg: print(time.strftime("%m-%d %H:%M:%S"), q.HOST, msg, flush=True)
    where = q.check_device(env)
    listed = jobs()
    log(f"scaling supervisor started on {where}; {len(listed)} runs; up to {slots} at once; results in {ROOT}")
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
                log(f"finished {key}: {result['status']} validation={result.get('validation')} "
                    f"in {result.get('seconds', 0) / 60:.1f} min")
        live_here = q.reconcile(log)
        opened = {key for key, _, _ in q.open_claims()}
        missing = [j for j in listed if q.outcome(j["id"]) is None]
        if not missing and not live_here:
            broken = [j["id"] for j in listed if q.outcome(j["id"])["status"] == "infrastructure_failure"]
            for key in broken:
                log(f"NEEDS ATTENTION - {key}: infrastructure failure")
            log("every listed job has a result; supervisor exiting")
            return
        startable = [j for j in missing if j["id"] not in opened]
        free = slots - len(live_here)
        others = q.other_users_on_gpu() if free > 0 and startable else set()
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
                q.write_json(folder / "job.json", j)
                with (folder / "worker.log").open("a") as out:
                    proc = subprocess.Popen([sys.executable, "-u", "-m", "icl.softmax_conditioning.scaling", "trial",
                                             j["id"]], stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(STUDY),
                                            start_new_session=True)
                q.write_json(path, dict(host=q.HOST, pid=proc.pid, started=time.time()))
                active[j["id"]] = (proc, path)
                log(f"started {j['id']} (PID {proc.pid}, attempt {path.name.rsplit('.try', 1)[1]})")
                time.sleep(3)
        time.sleep(10)


def run_trial(key):
    check_environment()
    from icl.softmax_conditioning.core import train
    j = trial_job(key)
    folder = ROOT / "runs" / key
    record = train(j, folder, device="cuda")
    record["job"] = j
    q.write_json(ROOT / "outcomes" / f"{key}.json", record)


def status():
    listed = jobs()
    lines = []
    for d, n in (tuple(a) for a in PLAN["axes"]):
        cell = []
        for opt in OPTIMIZERS:
            outs = [q.outcome(j["id"]) for j in listed if (j["d"], j["N"], j["optimizer"]) == (d, n, opt)]
            cell.append(f"{opt} {sum(o is not None for o in outs)}/{len(outs)}")
        lines.append(f"d={d:<4d} N={n:<4d} " + "  ".join(cell))
    done = sum(q.outcome(j["id"]) is not None for j in listed)
    return "\n".join(lines) + f"\n{done}/{len(listed)} runs have results"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["supervise", "status", "trial"])
    parser.add_argument("key", nargs="?")
    args = parser.parse_args()
    if args.command == "supervise":
        supervise()
    elif args.command == "status":
        print(status())
    else:
        run_trial(args.key)
