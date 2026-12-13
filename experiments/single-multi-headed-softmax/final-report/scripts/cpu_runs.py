"""CPU runs of the final revision (logs/DEVIATIONS.md, 2026-12-11 16:30): the E1 and E3 runs the GPU queue could not
finish because both A100s were taken by other users' jobs. Same jobs as gpu_runs.py (batchgrid.job(..., "scaling"),
72,000 updates, the seed-10 sweep's settings and source hash), run by batchtrain.train on CPU with 2 threads. Only
whole (point, seed) groups, so the optimizers of a comparison still see the same prompts.

  python cpu_runs.py list <block>
  python cpu_runs.py run <block> <root> <processes> [--part i/n] [--smoke STEPS] [--limit K]
blocks:
  e1rest  d = 32 (N = 40), N = 20 and N = 10 (d = 20), seeds 11 and 12, all three optimizers (18 runs)
  d64     d = 64 (N = 40), seeds 10-12: Adam 3e-4 / 1e-4 / 3e-5, Muon 0.03 / 0.01 / 0.001, SGD 0.01 / 0.003 (24 runs)
  ext     Muon 0.0003 at d = 64, seed 501 (the last E3 extension)
--part i/n keeps every n-th job starting at i (0-based), to split a block between hosts.
"""
import sys
import time
import multiprocessing as mp
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_runs as G                                   # same job builder, settings and provenance helpers

D64_RATES = {"adam": [3e-4, 1e-4, 3e-5], "muon": [0.03, 0.01, 0.001], "sgd": [0.01, 0.003]}


def jobs(block, smoke=None):
    out = []
    if block == "e1rest":
        for d, n in ((32, 40), (20, 20), (20, 10)):
            for seed in (11, 12):
                for opt in ("muon", "adam", "sgd"):
                    out.append(G.build(opt, G.SETTINGS[opt], seed, d, n, smoke))
    elif block == "d64":
        for seed in (10, 11, 12):
            for opt, rates in D64_RATES.items():
                for lr in rates:
                    out.append(G.build(opt, dict(G.SETTINGS[opt], lr=lr), seed, 64, 40, smoke))
    elif block == "ext":
        out.append(G.build("muon", dict(G.SETTINGS["muon"], lr=0.0003), G.E3_SEED, 64, 40, smoke))
    else:
        raise ValueError(block)
    return out


def run_one(args):
    j, root, provenance = args
    root = Path(root)
    out = root / "outcomes" / f"{j['id']}.json"
    if out.exists():
        return j["id"], "skipped (has an outcome)"
    import json
    from icl.softmax_conditioning import batchtrain
    folder = root / "runs" / j["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(j, indent=1))
    try:
        record = batchtrain.train(j, folder, device="cpu")
    except Exception as error:
        record = dict(status="failure", reason=f"{type(error).__name__}: {error}")
    record["job"] = j
    record["provenance"] = dict(provenance, pid=os.getpid(), load_at_end=os.getloadavg(),
                                finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, default=str))
    tmp.replace(out)
    return j["id"], record.get("status")


def main():
    args = sys.argv[1:]
    def option(name, default=None):
        if name in args:
            i = args.index(name)
            value = args[i + 1]
            del args[i:i + 2]
            return value
        return default
    smoke = option("--smoke")
    smoke = int(smoke) if smoke else None
    limit = option("--limit")
    part = option("--part")
    command, block = args[0], args[1]
    G.check_settings()
    listed = jobs(block, smoke)
    if part:
        i, n = (int(v) for v in part.split("/"))
        listed = listed[i::n]
    if limit:
        listed = listed[:int(limit)]
    if command == "list":
        for j in listed:
            print(j["id"])
        print(len(listed), "jobs")
        return
    root, processes = Path(args[2]), int(args[3])
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "outcomes").mkdir(parents=True, exist_ok=True)
    import socket
    provenance = dict(command=" ".join([sys.executable] + sys.argv), cwd=os.getcwd(), host=socket.gethostname(),
                      script=str(Path(__file__).resolve()), script_sha256=G.sha(__file__),
                      gpu_runs_sha256=G.sha(G.__file__), device="cpu",
                      env={k: os.environ.get(k) for k in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")},
                      python=sys.version.split()[0], started=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    listed.sort(key=lambda j: 0 if j["optimizer"] == "muon" else 1)      # the slow Muon runs first
    print(time.strftime("%H:%M:%S"), f"{len(listed)} jobs ({block}{' part ' + part if part else ''}), "
          f"{processes} at a time", flush=True)
    with mp.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
        for key, status in pool.imap_unordered(run_one, [(j, str(root), provenance) for j in listed]):
            print(time.strftime("%H:%M:%S"), key, status, flush=True)
    print(time.strftime("%H:%M:%S"), "all jobs done", flush=True)


if __name__ == "__main__":
    main()
