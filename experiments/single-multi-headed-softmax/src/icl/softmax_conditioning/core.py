"""One run of the conditioning study: train, then held-out and per-direction evaluation.

Model, evaluator and the Adam/Muon setup are imported unchanged from icl.softmax_onset.
The only change to the data is the input covariance (see `prompts`).
"""
import json
import math
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from icl.softmax_conditioning.identity import source_identity
from icl.softmax_onset.data import bayes_query, evaluate
from icl.softmax_onset.model import SoftmaxRegressor
from icl.softmax_onset.train import optimizer_for

STUDY = Path(__file__).resolve().parents[3]
PLAN = json.loads((STUDY / "studies/softmax-conditioning/plan.json").read_text())
_ROTATIONS = {}


def spectrum(d, kappa, device):
    """Log-spaced eigenvalues 1 .. 1/kappa, rescaled to sum to d (largest first)."""
    lam = torch.logspace(0, -math.log10(kappa), d, dtype=torch.float64)
    return (lam * d / lam.sum()).to(device=device, dtype=torch.float32)


def rotation(d, device):
    """Fixed random orthogonal matrix; its columns are the covariance eigen-directions when rotate=True."""
    key = (d, str(device))
    if key not in _ROTATIONS:
        generator = torch.Generator().manual_seed(PLAN["rotation_seed"])
        q, r = torch.linalg.qr(torch.randn(d, d, generator=generator, dtype=torch.float64))
        _ROTATIONS[key] = (q * torch.sign(torch.diagonal(r))).to(device=device, dtype=torch.float32)
    return _ROTATIONS[key]


def prompts(batch, n, d, seed, device, kappa, rotate=False):
    """softmax_onset.data.prompts with x ~ N(0, Q diag(spectrum) Q^T), Q = I unless rotate.

    The same random draws are used for every kappa and rotation; kappa=1 without rotation
    reproduces softmax_onset.data.prompts exactly.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn(batch, d, generator=generator, device=device)
    x = torch.randn(batch, n + 1, d, generator=generator, device=device) * spectrum(d, kappa, device).sqrt()
    if rotate:
        x = x @ rotation(d, device).T
    y = torch.einsum("bnd,bd->bn", x, w)
    z = torch.cat((x, y.unsqueeze(-1)), dim=-1)
    z[:, -1, -1] = 0
    return z, y[:, -1], w


def seeds(seed, d, n):
    """Same formulas as softmax_onset.study.recipe, so optimizers and rates share init and prompts."""
    return dict(model_seed=300000 + seed, data_seed=10000000 + seed * (PLAN["steps"] + 1),
                evaluation_seed=900000 + seed * 10000 + d * 100 + n)


def make_optimizer(network, job):
    """softmax_onset.train.optimizer_for, with optional overrides that leave the defaults bit-identical.

    job["momentum"]: SGD momentum, or Muon's momentum on Q/K/V/output.
    job["aux_lr"]: Muon's auxiliary Adam rate on read-in/read-out.
    job["beta1"], job["beta2"]: Adam's betas.
    """
    if job["optimizer"] == "sgd":
        return torch.optim.SGD(network.parameters(), lr=job["lr"], momentum=job.get("momentum", PLAN["sgd_momentum"]))
    optimizer = optimizer_for(network, dict(name=job["optimizer"], lr=job["lr"],
                                            aux_lr=job.get("aux_lr", PLAN["muon_aux_lr"])))
    if job["optimizer"] == "adam" and ("beta1" in job or "beta2" in job):
        for group in optimizer.param_groups:
            group["betas"] = (job.get("beta1", group["betas"][0]), job.get("beta2", group["betas"][1]))
    if job["optimizer"] == "muon" and "momentum" in job:
        for group in optimizer.param_groups:
            if group["use_muon"]:
                group["momentum"] = job["momentum"]
    return optimizer


def finite_or_none(values):
    return [float(f"{v:.5g}") if math.isfinite(v) else None for v in values]


def direction_errors(network, z, w, d, basis=None):
    """err_j = E[((d yhat / d x_q - w) . e_j)^2] over the given prompts (1 = ignored, 0 = learned).

    e_j are the covariance eigen-directions: coordinate axes, or the columns of `basis` when the
    inputs are rotated. Gradients are taken with respect to the prompt only, so parameters'
    .grad and the optimizer are untouched and training is unaffected.
    """
    total = torch.zeros(d, device=z.device, dtype=torch.float64)
    for zc, wc in zip(z.split(256), w.split(256)):
        zc = zc.clone().requires_grad_(True)
        diff = torch.autograd.grad(network(zc).sum(), zc)[0][:, -1, :d] - wc
        if basis is not None:
            diff = diff @ basis
        total += diff.square().sum(0).double()
    return (total / z.shape[0]).tolist()


@torch.no_grad()
def heldout(network, kappa, device, folder, d, n, rotate=False, contexts=None):
    """Query MSE/d on shared held-out prompts at several context lengths, with label controls and the Bayes floor.

    contexts: the context lengths to test (default: the plan's); those longer than n are skipped.
    """
    h = PLAN["heldout"]
    z, target, w = prompts(h["prompts"], n, d, h["seed"], device, kappa, rotate)
    shuffle = torch.Generator(device=device).manual_seed(h["seed"] + 1)
    out, per_prompt = {}, {}
    for k in sorted({c for c in (h["contexts"] if contexts is None else contexts) if c <= n}):
        sub = torch.cat((z[:, :k], z[:, -1:]), dim=1)
        floor = bayes_query(sub, w) if k > 0 else torch.zeros_like(target)
        out[f"bayes@{k}"] = float((floor - target).square().mean() / d)
        variants = {"correct": sub}
        if k > 0:
            zeroed = sub.clone()
            zeroed[:, :-1, -1] = 0
            shuffled = sub.clone()
            order = torch.argsort(torch.rand(sub.shape[0], k, generator=shuffle, device=device), dim=1)
            shuffled[:, :-1, -1] = torch.gather(sub[:, :-1, -1], 1, order)
            variants.update(zeroed=zeroed, shuffled=shuffled)
        for label, prompt in variants.items():
            errors = (torch.cat([network(p) for p in prompt.split(256)]) - target).square() / d
            out[f"{label}@{k}"] = float(errors.mean())
            if label == "correct":
                per_prompt[k] = errors.cpu()
    torch.save(per_prompt, folder / "heldout_errors.pt")
    return out


def per_direction(network, kappa, device, d, n, rotate=False):
    """direction_errors on the shared held-out prompts."""
    h = PLAN["heldout"]
    z, _, w = prompts(h["prompts"], n, d, h["seed"], device, kappa, rotate)
    return direction_errors(network, z, w, d, rotation(d, device) if rotate else None)


def setup(job, device):
    """Everything a run needs before its first update: sizes, seeds, network, optimizer, validation prompts.

    Shared by train and icl.softmax_conditioning.replay, so a replay is the same computation as the run.
    """
    d, n, kappa = job.get("d", PLAN["d"]), job.get("N", PLAN["N"]), job["kappa"]   # d/N overrides: scaling study, tests
    rotate = job.get("rotate", False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    s = seeds(job["seed"], d, n)
    network = SoftmaxRegressor(d, PLAN["width"], PLAN["heads"], PLAN["initialization_std"], s["model_seed"]).to(device)
    optimizer = make_optimizer(network, job)
    ev_z, ev_y, ev_w = prompts(PLAN["evaluation_prompts"], n, d, s["evaluation_seed"], device, kappa, rotate)
    oracle = bayes_query(ev_z, ev_w)
    k = PLAN["direction_probe_prompts"]
    return SimpleNamespace(d=d, n=n, kappa=kappa, rotate=rotate, seeds=s, device=device, network=network,
                           optimizer=optimizer, validation=(ev_z, ev_y, oracle), probe=(ev_z[:k], ev_w[:k]),
                           basis=rotation(d, device) if rotate else None)


def measure(run, step, began):
    """One evaluation row (softmax_onset's validation metrics plus the per-direction error) and whether it is finite."""
    run.network.eval()
    values = evaluate(run.network, *run.validation)
    values.update(step=step, seconds=time.monotonic() - began)
    finite = all(math.isfinite(values[k]) for k in ("normalized_mse", "learned_fraction", "label_effect"))
    if finite:
        values["direction_error"] = finite_or_none(direction_errors(run.network, *run.probe, run.d, run.basis))
    return values, finite


def update(run, step):
    """Apply update number `step` on its own fresh minibatch; return its training loss (None if not finite)."""
    run.network.train()
    z, y, _ = prompts(PLAN["batch_size"], run.n, run.d, run.seeds["data_seed"] + step, run.device, run.kappa, run.rotate)
    run.optimizer.zero_grad(set_to_none=True)
    loss = .5 * (run.network(z) - y).square().mean() / run.d
    if not torch.isfinite(loss):
        return None
    loss.backward()
    run.optimizer.step()
    return loss.detach()


def save_state(run, step, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=run.network.state_dict(), optimizer=run.optimizer.state_dict(), step=step), path)


def train(job, folder, device="cuda"):
    """Fresh prompts every update; validation every eval_every updates; loss as in softmax_onset.

    Optional job keys, none of which changes the training itself:
      fine_until, fine_every: evaluate every fine_every updates up to update fine_until;
      loss_log: save the training loss of every update to train_loss.npy (NaN after a divergence);
      checkpoint_every: save model and optimizer state after every that many updates, in checkpoints/;
      heldout_contexts: context lengths for the final held-out test.
    """
    steps = int(os.environ.get("ICL_COND_STEPS", PLAN["steps"]))      # override only for smoke tests
    run = setup(job, device)
    d, n, kappa, rotate = run.d, run.n, run.kappa, run.rotate
    fine_until, fine_every = job.get("fine_until", 0), job.get("fine_every", PLAN["eval_every"])   # finer early evaluation
    keep_every = job.get("checkpoint_every")
    losses = torch.full((steps,), float("nan"), device=device) if job.get("loss_log") else None
    began, status, values, step = time.monotonic(), "completed", None, 0
    with (folder / "metrics.jsonl").open("w") as log:
        for step in range(steps + 1):
            if keep_every and step % keep_every == 0 and step < steps:
                save_state(run, step, folder / "checkpoints" / f"step{step:06d}.pt")
            every = fine_every if step <= fine_until else PLAN["eval_every"]
            if step % every == 0 or step == steps:
                values, finite = measure(run, step, began)
                log.write(json.dumps(values if finite else dict(step=step, nonfinite=True), allow_nan=False) + "\n")
                log.flush()
                if not finite or values["normalized_mse"] > 50:
                    status = "diverged"
                    break
            if step == steps:
                break
            loss = update(run, step)
            if loss is None:
                status = "diverged"
                break
            if losses is not None:
                losses[step] = loss
    if losses is not None:
        np.save(folder / "train_loss.npy", losses.cpu().numpy())
    network, optimizer = run.network, run.optimizer
    record = dict(id=job["id"], status=status, steps=steps, last_step=step, rotate=rotate,
                  host=socket.gethostname().split(".")[0], device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                  torch=torch.__version__, source=source_identity(), seconds=time.monotonic() - began)
    if status == "completed":
        torch.save(dict(model=network.state_dict(), optimizer=optimizer.state_dict(), step=steps), folder / "final.pt")
        network.eval()
        record.update(validation=values["normalized_mse"], learned_fraction=values["learned_fraction"],
                      heldout=heldout(network, kappa, device, folder, d, n, rotate, job.get("heldout_contexts")),
                      per_direction=finite_or_none(per_direction(network, kappa, device, d, n, rotate)))
        valid = [e for e in record["per_direction"] if e is not None]
        record["equal_weight"] = sum(valid) / len(valid) if len(valid) == d else None
    return record
