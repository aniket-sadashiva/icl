"""How far do Adam's and Muon's update rules move along each direction of the true gradient?

Port of the plateau measurement used for the 12-layer model. For one training state:
  1. Rebuild the state exactly by replaying the run to update `step` (runs are deterministic).
  2. Freeze the weights. Estimate the true gradient G of each weight matrix from many
     independent minibatches, split into two halves: directions come from half 1 (SVD) and
     the gradient strength along them is re-measured on half 2, so a direction that is only
     noise shows up with strength near zero.
  3. Feed a separate stream of minibatch gradients to Adam's rule and to Muon's rule and take
     the update direction U each would apply (Muon only on Q/K/V/output, as in training).
  4. Report u_k^T U v_k for the top singular directions k: how far each rule moves along
     direction k per unit learning rate. Plain gradient descent would move s_k (the strength).

  PYTHONPATH=src python -m icl.softmax_conditioning.directionality <kappa> <optimizer> <lr> <seed> <step> [...]
"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

from icl.softmax_conditioning import core

MATRICES = ("query", "key", "value", "output", "read_in")
STREAM, GRADIENT_BATCHES, TOP = 200, 400, 8


def state_at(job, step, device):
    """Replay `job` to `step` updates and return the network (bit-identical to the original run)."""
    folder = Path(tempfile.mkdtemp(prefix="direction-state-"))
    os.environ["ICL_COND_STEPS"] = str(step)
    try:
        core.train(job, folder, device)
        d, n = job.get("d", core.PLAN["d"]), job.get("N", core.PLAN["N"])
        seeds = core.seeds(job["seed"], d, n)
        net = core.SoftmaxRegressor(d, core.PLAN["width"], core.PLAN["heads"], core.PLAN["initialization_std"],
                                    seeds["model_seed"]).to(device)
        net.load_state_dict(torch.load(folder / "final.pt", map_location=device, weights_only=False)["model"])
        return net
    finally:
        os.environ.pop("ICL_COND_STEPS", None)
        for f in folder.iterdir():
            f.unlink()
        folder.rmdir()


def gradients(net, kappa, rotate, seed, device):
    """Minibatch gradients of the training loss at frozen weights, from a stream of fresh prompts."""
    d, n, batch = net.d, core.PLAN["N"], core.PLAN["batch_size"]
    params = [getattr(net, name).weight for name in MATRICES]
    z, y, _ = core.prompts(batch, n, d, seed, device, kappa, rotate)
    loss = .5 * (net(z) - y).square().mean() / d
    return torch.autograd.grad(loss, params)


def zeropower(g):
    location = core.STUDY / "third_party/Muon/muon.py"
    spec = importlib.util.spec_from_file_location("pinned_muon_for_directionality", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.zeropower_via_newtonschulz5(g, 5)


def measure(job, step, device="cuda"):
    kappa, rotate = job["kappa"], job.get("rotate", False)
    net = state_at(job, step, device)
    hidden = {"query", "key", "value", "output"}
    # stream 1: optimizer rules on frozen weights (Adam betas (0.9, 0.999); Muon momentum 0.95, Nesterov)
    m = [None] * len(MATRICES)
    v = [None] * len(MATRICES)
    mom = [None] * len(MATRICES)
    last = None
    for t in range(1, STREAM + 1):
        g = gradients(net, kappa, rotate, 700_000_000 + t, device)
        for i, gi in enumerate(g):
            m[i] = gi * 0.1 if m[i] is None else 0.9 * m[i] + 0.1 * gi
            v[i] = gi * gi * 0.001 if v[i] is None else 0.999 * v[i] + 0.001 * gi * gi
            mom[i] = gi * 0.05 if mom[i] is None else 0.95 * mom[i] + 0.05 * gi
        last = g
    adam = [(m[i] / (1 - 0.9 ** STREAM)) / ((v[i] / (1 - 0.999 ** STREAM)).sqrt() + 1e-8) for i in range(len(MATRICES))]
    muon = {i: zeropower(last[i].lerp(mom[i], 0.95)).float() for i, name in enumerate(MATRICES) if name in hidden}
    # stream 2: true gradient from independent batches, in two halves
    halves = [[torch.zeros_like(p) for p in last] for _ in range(2)]
    for k in range(GRADIENT_BATCHES):
        for i, gi in enumerate(gradients(net, kappa, rotate, 800_000_000 + k, device)):
            halves[k % 2][i] += gi / (GRADIENT_BATCHES // 2)
    rows = []
    for i, name in enumerate(MATRICES):
        g1, g2 = halves[0][i], halves[1][i]
        u, s, vh = torch.linalg.svd(g1, full_matrices=False)
        top = min(TOP, s.numel())
        strength = [(u[:, k] @ g2 @ vh[k]).item() for k in range(top)]
        row = dict(matrix=name, shape=list(g1.shape), strength=strength,
                   adam_move=[(u[:, k] @ adam[i] @ vh[k]).item() for k in range(top)],
                   gradient_norm=((g1 + g2) / 2).norm().item())
        if i in muon:
            row["muon_move"] = [(u[:, k] @ muon[i] @ vh[k]).item() for k in range(top)]
        rows.append(row)
    return dict(job=job, step=step, rows=rows)


def report(result, adam_lr, muon_lr):
    lines = [f"kappa={result['job']['kappa']}  state: {result['job']['optimizer']} run at update {result['step']}"]
    for row in result["rows"]:
        s1 = row["strength"][0]
        lines.append(f"  {row['matrix']:8s} " + "  ".join(
            f"k{k + 1}: grad {row['strength'][k] / s1:7.4f} adam {adam_lr * row['adam_move'][k]:.2e}"
            + (f" muon {muon_lr * row['muon_move'][k]:.2e}" if "muon_move" in row else "")
            for k in range(min(4, len(row["strength"])))))
    return "\n".join(lines)


if __name__ == "__main__":
    kappa, opt, lr, seed, step = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    job = dict(id="direction", kappa=kappa, optimizer=opt, lr=lr, seed=seed, rotate="--rotate" in sys.argv)
    result = measure(job, step)
    print(json.dumps(result))
