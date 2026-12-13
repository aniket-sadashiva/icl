"""GPU runs of the final revision (see ../PROTOCOL.md): E1 (seeds 11 and 12 of the dimension and context-length sweeps)
and E3 (learning-rate scan at d = 64 on tuning seed 501, then confirmation of the selections on seeds 10-12).

  python gpu_runs.py list <stages>
  python gpu_runs.py run <stages> <processes> [--smoke STEPS] [--extra opt:lr,...] [--stagger SECONDS] [--limit K]
  stages joined by '+': e3scan, e1, e3confirm (e3confirm reads results/e3/selection.json)

Jobs are built exactly as tmp/scaling-d20n40/scaling_d20.py builds the seed-10 sweep: batchgrid.job(1, opt, setting,
seed, "scaling", d, N) with 72,000 updates, run by batchtrain.train on CUDA. Only the seed (E1) or the learning rate and
seed (E3) differ. Before a run starts, its worker waits while any other user's process is on the GPU (our rule: GPU
phases stay exclusive). Each outcome carries a provenance block. Run from the study tree with PYTHONPATH=src.
"""
import hashlib
import json
import multiprocessing as mp
import os
import pwd
import socket
import subprocess
import sys
import time
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
STUDY = Path("/scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax")
SEED10_SCRIPT = Path("/scratch/aniketsadashiva/tmp/scaling-d20n40/scaling_d20.py")
ROOT = CAMPAIGN / "results" / "gpu"
EXPECTED_SOURCE = "3aa1365b64e4a61757c80f4d3e9adfcb2e5681d7fd06176fd31287fba79fe01e"
SETTINGS = {"muon": dict(lr=0.03, momentum=0.2, aux_lr=1e-5, batch_size=64),
            "adam": dict(lr=3e-4, beta1=0.6, beta2=0.9999, batch_size=64),
            "sgd": dict(lr=0.01, momentum=0.95, batch_size=64)}
POINTS = [(d, 40) for d in (4, 8, 16, 20, 32, 64)] + [(20, n) for n in (10, 20, 80, 160)]
E1_SEEDS = (11, 12)
E3_SEED = 501
E3_WINDOWS = {"adam": [3e-5, 1e-4, 3e-4, 1e-3, 3e-3], "muon": [0.003, 0.01, 0.03, 0.1, 0.2],
              "sgd": [0.001, 0.003, 0.01, 0.03, 0.1]}
STEPS = 72000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_settings():
    """The settings and points must equal the seed-10 sweep's (tmp/scaling-d20n40/scaling_d20.py)."""
    sys.path.insert(0, str(SEED10_SCRIPT.parent))
    import scaling_d20 as S
    assert S.SETTINGS == SETTINGS and S.POINTS == POINTS, "settings differ from the seed-10 sweep"


def build(opt, setting, seed, d, n, smoke=None):
    from icl.softmax_conditioning import batchgrid as G
    from icl.softmax_conditioning import batchtrain
    j = G.job(G.PLAN["scaling"]["kappa"], opt, setting, seed, "scaling", d=d, n=n)
    j["source"] = batchtrain.identity(G.PLAN["training"])
    assert j["source"] == EXPECTED_SOURCE, "training source changed since the seed-10 sweep"
    assert STEPS <= j["data_stride"], "prompt streams of different seeds would overlap"
    if smoke:
        j["steps"], j["id"] = smoke, j["id"] + f"-smoke{smoke}"
    else:
        j["steps"], j["id"] = STEPS, j["id"] + f"-steps{STEPS}"
    return j


def jobs(stages, smoke=None, extra=()):
    out = []
    for stage in stages.split("+"):
        if stage == "e3scan":
            listed = [(o, lr) for o, window in E3_WINDOWS.items() for lr in window] + list(extra)
            for opt, lr in listed:
                out.append(build(opt, dict(SETTINGS[opt], lr=lr), E3_SEED, 64, 40, smoke))
        elif stage == "e3extra":                                              # only the --extra rates (no duplicates)
            for opt, lr in extra:
                out.append(build(opt, dict(SETTINGS[opt], lr=lr), E3_SEED, 64, 40, smoke))
        elif stage == "e3confirmlist":                                       # confirmations of final selections, given as --extra
            for opt, lr in extra:
                if lr == SETTINGS[opt]["lr"]:
                    continue
                for seed in (10, 11, 12):
                    out.append(build(opt, dict(SETTINGS[opt], lr=lr), seed, 64, 40, smoke))
        elif stage == "e1":
            for d, n in sorted(POINTS, key=lambda p: -p[1]):                  # longest prompts first
                for opt in ("muon", "adam", "sgd"):
                    for seed in E1_SEEDS:
                        out.append(build(opt, SETTINGS[opt], seed, d, n, smoke))
        elif stage == "e3confirm":
            selection = json.loads((CAMPAIGN / "results" / "e3" / "selection.json").read_text())
            for opt, picks in selection["selected"].items():
                for lr in sorted({picks["A"], picks["B"]}):
                    for seed in (10, 11, 12):
                        if lr == SETTINGS[opt]["lr"]:
                            continue                                          # E1 and seed 10 already ran it
                        out.append(build(opt, dict(SETTINGS[opt], lr=lr), seed, 64, 40, smoke))
        else:
            raise ValueError(stage)
    ids = [j["id"] for j in out]
    assert len(set(ids)) == len(ids), "duplicate job ids"
    return out


def others_on_gpu():
    """(pid, user, name) of compute processes on the GPU that belong to another user."""
    me = pwd.getpwuid(os.getuid()).pw_name
    text = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=60).stdout
    found = []
    for line in text.strip().splitlines():
        pid, name = (s.strip() for s in line.split(",", 1))
        try:
            user = pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
        except (FileNotFoundError, KeyError, ValueError):
            user = "?"
        if user != me:
            found.append((pid, user, name))
    return found


def run_one(args):
    j, root, provenance = args
    root = Path(root)
    out = root / "outcomes" / f"{j['id']}.json"
    if out.exists():
        return j["id"], "skipped (has an outcome)"
    waited = 0
    while others_on_gpu():
        time.sleep(60)
        waited += 60
    import torch
    from icl.softmax_conditioning import batchtrain
    folder = root / "runs" / j["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(j, indent=1))
    try:
        record = batchtrain.train(j, folder, device="cuda")
    except Exception as error:
        record = dict(status="failure", reason=f"{type(error).__name__}: {error}")
    record["job"] = j
    record["provenance"] = dict(provenance, waited_for_gpu_seconds=waited, pid=os.getpid(),
                                load_at_end=os.getloadavg(), finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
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
    extra = [(s.split(":")[0], float(s.split(":")[1])) for s in option("--extra", "").split(",") if s]
    stagger = float(option("--stagger", "0"))
    limit = option("--limit")
    command, stages = args[0], args[1]
    check_settings()
    listed = jobs(stages, smoke, extra)
    if limit:
        listed = listed[:int(limit)]
    if command == "list":
        for j in listed:
            print(j["id"])
        print(len(listed), "jobs")
        return
    processes = int(args[2])
    root = ROOT if not smoke else CAMPAIGN / "results" / "gpu-smoke"
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "outcomes").mkdir(parents=True, exist_ok=True)
    provenance = dict(command=" ".join([sys.executable] + sys.argv), cwd=os.getcwd(), host=socket.gethostname(),
                      script=str(Path(__file__).resolve()), script_sha256=sha(__file__),
                      env={k: os.environ.get(k) for k in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
                                                           "CUDA_MPS_PIPE_DIRECTORY", "CUDA_VISIBLE_DEVICES")},
                      python=sys.version.split()[0], started=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    print(time.strftime("%H:%M:%S"), f"{len(listed)} jobs ({stages}), {processes} at a time", flush=True)
    work = [(j, str(root), provenance) for j in listed]

    def report(result):
        print(time.strftime("%H:%M:%S"), *result, flush=True)

    def failed(error):
        print(time.strftime("%H:%M:%S"), "worker error:", repr(error), flush=True)

    pool = mp.get_context("spawn").Pool(processes, maxtasksperchild=1)
    for i, item in enumerate(work):                    # stagger the first starts so the imports do not all hit NFS at once
        pool.apply_async(run_one, (item,), callback=report, error_callback=failed)
        if stagger and i < processes:
            time.sleep(stagger)
    pool.close()
    pool.join()
    print(time.strftime("%H:%M:%S"), "all jobs done", flush=True)


if __name__ == "__main__":
    main()
