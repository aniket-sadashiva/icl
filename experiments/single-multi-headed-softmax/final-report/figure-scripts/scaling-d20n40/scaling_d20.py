"""One-layer softmax scaling sweep anchored at the tuning point (the user, 2026-12-07: "N=40 and d=20 as the fixed
ones", single seed, on armada's A100): dimension sweep at N = 40 and context sweep at d = 20, batch 64, kappa = 1,
each optimizer at its bracketed batch-64 setting (the same as batch64_scaling.py). Points: d = 4, 8, 16, 20, 32, 64
at N = 40 and N = 10, 20, 80, 160 at d = 20 (d = 128, N = 5, 30, 320 dropped to finish quickly). Seed 10.
Jobs are built by batchgrid.job(..., "scaling") exactly as the CPU sweeps; only the device differs (CUDA draws
different prompts than CPU, so this sweep is internally consistent but not bit-comparable with the CPU runs).

  python scaling_d20.py run <results folder> <processes> [smoke steps] [--steps S]
(--steps 72000: the 2026-12-07 rerun of every point at 3x the training, so all points share one budget)
  python scaling_d20.py status <results folder>
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

from icl.softmax_conditioning import batchgrid as G
from icl.softmax_conditioning import batchtrain

SETTINGS = {"muon": dict(lr=0.03, momentum=0.2, aux_lr=1e-5, batch_size=64),
            "adam": dict(lr=3e-4, beta1=0.6, beta2=0.9999, batch_size=64),
            "sgd": dict(lr=0.01, momentum=0.95, batch_size=64)}
POINTS = [(d, 40) for d in (4, 8, 16, 20, 32, 64)] + [(20, n) for n in (10, 20, 80, 160)]
SEEDS = (10,)


STEPS = None                                          # set by "run ... --steps S": every job trains S updates


def jobs(smoke=None):
    source = batchtrain.identity(G.PLAN["training"])
    out = []
    for d, n in POINTS:
        for opt in ("muon", "adam", "sgd"):
            for seed in SEEDS:
                j = G.job(G.PLAN["scaling"]["kappa"], opt, SETTINGS[opt], seed, "scaling", d=d, n=n)
                j["source"] = source
                if smoke:
                    j["steps"], j["id"] = smoke, j["id"] + f"-smoke{smoke}"
                elif STEPS:
                    assert STEPS <= j["data_stride"], "prompt streams of different seeds would overlap"
                    j["steps"], j["id"] = STEPS, j["id"] + f"-steps{STEPS}"
                out.append(j)
    assert len({j["id"] for j in out}) == len(out) == len(POINTS) * 3 * len(SEEDS)
    return out


def run_one(args):
    j, root = args
    root = Path(root)
    out = root / "outcomes" / f"{j['id']}.json"
    if out.exists():
        return j["id"], "skipped (has an outcome)"
    folder = root / "runs" / j["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(j, indent=1))
    try:
        record = batchtrain.train(j, folder, device="cuda")
    except Exception as error:
        record = dict(status="failure", reason=f"{type(error).__name__}: {error}")
    record["job"] = j
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, default=str))
    tmp.replace(out)
    return j["id"], record.get("status")


def main():
    global STEPS
    if "--steps" in sys.argv:
        i = sys.argv.index("--steps")
        STEPS = int(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    command, root = sys.argv[1], Path(sys.argv[2])
    if command == "status":
        done = {p.stem: json.loads(p.read_text()).get("status") for p in (root / "outcomes").glob("*.json")}
        print(f"{len(done)}/{len(jobs())} jobs have an outcome; {sorted(set(done.values()))}")
        return
    processes = int(sys.argv[3])
    smoke = int(sys.argv[4]) if len(sys.argv) > 4 else None
    listed = jobs(smoke)
    if smoke:
        listed = [j for j in listed if (j["d"], j["N"], j["optimizer"]) in ((20, 40, "muon"), (20, 160, "adam"))]
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "outcomes").mkdir(exist_ok=True)
    todo = sorted(listed, key=lambda j: -j["N"])                     # longest prompts first
    print(time.strftime("%H:%M:%S"), f"{len(todo)} jobs, {processes} at a time", flush=True)
    with mp.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
        for key, status in pool.imap_unordered(run_one, [(j, str(root)) for j in todo]):
            print(time.strftime("%H:%M:%S"), key, status, flush=True)
    print(time.strftime("%H:%M:%S"), "all jobs done", flush=True)


if __name__ == "__main__":
    main()
