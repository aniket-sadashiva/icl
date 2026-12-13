"""E4 (../PROTOCOL.md): Adam with Muon's read-in/read-out settings, the control for Muon's Adam-trained read-in and
read-out layers (reviewers 1, 3, 5).

  python hybrid_control.py list
  python hybrid_control.py identity-check <root>       wrapper with Adam's own settings must reproduce the Adam run
  python hybrid_control.py run <root> <processes> [--smoke STEPS] [--limit K]

Jobs: the batch-bracket study's batch-64 confirmation job of the Adam arm (batchgrid.job(kappa, "adam", setting, seed,
"confirm")) for kappa 1, 10, 100 and seeds 601-603, with one change: query, key, value and output keep the Adam arm's
setting, while read-in and read-out use the Muon arm's auxiliary Adam at that kappa (lr = Muon's aux lr, betas 0.9/0.95,
eps 1e-8, as in softmax_onset.train.optimizer_for). CPU, 2 threads, batchtrain.train. The optimizer comes from a
wrapper of core.make_optimizer; every other part of the run is the study's code. Run from the study tree with
PYTHONPATH=src.
"""
import hashlib
import json
import multiprocessing as mp
import os
import socket
import sys
import time
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
STUDY = Path("/scratch/aniketsadashiva/icl-softmax-conditioning/experiments/single-multi-headed-softmax")
BRACKET = STUDY / "artifacts" / "softmax-batch-bracket"
EXPECTED_SOURCE = "3aa1365b64e4a61757c80f4d3e9adfcb2e5681d7fd06176fd31287fba79fe01e"
# batch-64 selections of the batch-bracket study (paper, Table 4): Adam arm and Muon arm's auxiliary Adam rate
ADAM = {1: dict(lr=3e-4, beta1=0.6, beta2=0.9999, batch_size=64),
        10: dict(lr=3e-4, beta1=0.6, beta2=0.99999, batch_size=64),
        100: dict(lr=3e-4, beta1=0.8, beta2=0.999999, batch_size=64)}
MUON_AUX_LR = {1: 1e-5, 10: 1e-4, 100: 1e-4}
MUON_ID = {1: "k1-muon-lr0.03-m0.2-aux1e-05-B64-s{seed}", 10: "k10-muon-lr0.03-m0.2-aux0.0001-B64-s{seed}",
           100: "k100-muon-lr0.03-m0.6-aux0.0001-B64-s{seed}"}
SEEDS = (601, 602, 603)
MATTERS = ("kappa", "rotate", "optimizer", "seed", "steps", "data_stride", "eval", "threads", "probe", "loss_log",
           "final_tests", "batch_size", "lr", "beta1", "beta2")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adam_job(kappa, seed):
    """The Adam arm's confirmation job, checked against the job.json of the run that produced the paper's numbers."""
    from icl.softmax_conditioning import batchgrid as G
    from icl.softmax_conditioning import batchtrain
    j = G.job(kappa, "adam", ADAM[kappa], seed, "confirm")
    j["source"] = batchtrain.identity(G.PLAN["training"])
    assert j["source"] == EXPECTED_SOURCE
    original = json.loads((BRACKET / "runs" / j["id"] / "job.json").read_text())
    assert all(original[k] == j[k] for k in MATTERS), f"{j['id']}: job differs from the original run"
    for kappa_muon in (kappa,):
        assert (BRACKET / "outcomes" / (MUON_ID[kappa_muon].format(seed=seed) + ".json")).exists()
    return j


def hybrid_job(kappa, seed, smoke=None, aux=None):
    from icl.softmax_conditioning import batchtrain
    from icl.softmax_conditioning import batchgrid as G
    j = adam_job(kappa, seed)
    aux = aux or dict(lr=MUON_AUX_LR[kappa], betas=[0.9, 0.95], eps=1e-8)
    j["hybrid_aux"] = aux
    j["id"] = j["id"].replace("-adam-", "-adamhyb-") + f"-auxlr{aux['lr']:g}-auxb{aux['betas'][0]:g}_{aux['betas'][1]:g}"
    digest = hashlib.sha256(batchtrain.identity(G.PLAN["training"]).encode())
    digest.update(Path(__file__).read_bytes())
    j["source"] = digest.hexdigest()
    if smoke:
        j["steps"], j["id"] = smoke, j["id"] + f"-smoke{smoke}"
    return j


def install_wrapper():
    """core.make_optimizer, plus the two-group Adam for jobs with hybrid_aux (core.setup looks the name up per call)."""
    import torch
    from icl.softmax_conditioning import core
    original = core.make_optimizer
    if getattr(original, "hybrid_wrapper", False):
        return

    def make_optimizer(network, job):
        aux = job.get("hybrid_aux")
        if aux is None:
            return original(network, job)
        assert job["optimizer"] == "adam"
        hidden = [network.query.weight, network.key.weight, network.value.weight, network.output.weight]
        outer = [network.read_in.weight, network.read_out.weight]
        assert len(hidden) + len(outer) == len(list(network.parameters()))
        return torch.optim.Adam([dict(params=hidden, lr=job["lr"], betas=(job["beta1"], job["beta2"]), eps=1e-8),
                                 dict(params=outer, lr=aux["lr"], betas=tuple(aux["betas"]), eps=aux["eps"])])
    make_optimizer.hybrid_wrapper = True
    core.make_optimizer = make_optimizer


def run_one(args):
    j, root, provenance = args
    root = Path(root)
    out = root / "outcomes" / f"{j['id']}.json"
    if out.exists():
        return j["id"], "skipped (has an outcome)"
    install_wrapper()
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


def provenance():
    return dict(command=" ".join([sys.executable] + sys.argv), cwd=os.getcwd(), host=socket.gethostname(),
                script=str(Path(__file__).resolve()), script_sha256=sha(__file__),
                env={k: os.environ.get(k) for k in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS")},
                python=sys.version.split()[0], started=time.strftime("%Y-%m-%d %H:%M:%S %Z"))


def identity_check(root):
    """With read-in/read-out given the Adam arm's own settings, the wrapper must reproduce the Adam run's evaluations."""
    kappa, seed, steps = 10, 601, 64
    a = ADAM[kappa]
    j = hybrid_job(kappa, seed, smoke=steps, aux=dict(lr=a["lr"], betas=[a["beta1"], a["beta2"]], eps=1e-8))
    j["id"] += "-identitycheck"
    root = Path(root)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "outcomes").mkdir(parents=True, exist_ok=True)
    print(run_one((j, str(root), provenance())))
    mine = [json.loads(line) for line in (root / "runs" / j["id"] / "metrics.jsonl").open()]
    theirs = {r["step"]: r for r in map(json.loads, (BRACKET / "runs" / adam_job(kappa, seed)["id"] / "metrics.jsonl").open())}
    same = all(theirs[r["step"]]["learned_fraction"] == r["learned_fraction"] and
               theirs[r["step"]]["normalized_mse"] == r["normalized_mse"] for r in mine)
    for r in mine:
        print(r["step"], r["learned_fraction"], theirs[r["step"]]["learned_fraction"])
    print("IDENTICAL" if same else "DIFFERENT")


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
    command = args[0]
    if command == "identity-check":
        identity_check(args[1])
        return
    listed = [hybrid_job(k, s, smoke) for k in (10, 1, 100) for s in SEEDS]
    if limit:
        listed = listed[:int(limit)]
    if command == "list":
        for j in listed:
            print(j["id"])
        return
    root, processes = Path(args[1]), int(args[2])
    (root / "runs").mkdir(parents=True, exist_ok=True)
    (root / "outcomes").mkdir(parents=True, exist_ok=True)
    print(time.strftime("%H:%M:%S"), f"{len(listed)} jobs, {processes} at a time", flush=True)
    with mp.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
        for key, status in pool.imap_unordered(run_one, [(j, str(root), provenance()) for j in listed]):
            print(time.strftime("%H:%M:%S"), key, status, flush=True)
    print(time.strftime("%H:%M:%S"), "all jobs done", flush=True)


if __name__ == "__main__":
    main()
