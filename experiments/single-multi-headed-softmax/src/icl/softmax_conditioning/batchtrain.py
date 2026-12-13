"""One run at a given batch size and training-prompt budget (used by icl.softmax_conditioning.batchgrid).

Built from icl.softmax_conditioning.core without changing it: the same model, prompts, loss,
evaluator, optimizers, and model and validation seeds. What differs:
  - the batch size and the number of updates come from the job (updates = examples / batch);
  - evaluations happen at fixed numbers of training prompts seen, the same for every batch size;
  - the training data seed leaves room for `data_stride` updates per seed, so seeds never share
    prompts even at 48,000 updates (core's formula assumes 12,000);
  - the per-direction probe, the training-loss log and the final held-out tests are optional;
  - the run touches `heartbeat` in its folder every HEARTBEAT seconds, so the other host's supervisor
    can tell a slow run from a dead one (icl.softmax_conditioning.queue.heartbeat).
With data_stride equal to the base plan's steps and batch 128 it is the same computation as core.train.
"""
import hashlib
import json
import math
import socket
import time
from pathlib import Path

import numpy as np
import torch

from icl.softmax_conditioning import core
from icl.softmax_onset.data import evaluate

HEARTBEAT = 30


def identity(training):
    """Source hash of a run: core's (model, data, optimizers, base plan), this file, and the training settings."""
    digest = hashlib.sha256(core.source_identity().encode())
    digest.update(Path(__file__).read_bytes())
    digest.update(json.dumps(training, sort_keys=True).encode())
    return digest.hexdigest()


def data_seed(seed, stride):
    """Seed of update 0's training prompts; update t uses data_seed + t."""
    return 10_000_000 + seed * (stride + 1)


def schedule(batch, steps, plan):
    """Updates at which to evaluate: every plan["fine_every"] prompts up to plan["fine_until"], then every
    plan["every"] prompts, and the last update. Every point is a whole number of updates."""
    for key in ("fine_every", "fine_until", "every"):
        if plan[key] % batch:
            raise ValueError(f"{key}={plan[key]} prompts is not a whole number of batches of {batch}")
    fine_until = min(plan["fine_until"] // batch, steps)
    points = set(range(0, fine_until + 1, plan["fine_every"] // batch))
    points |= set(range(fine_until, steps + 1, plan["every"] // batch))
    points.add(steps)
    return sorted(points)


def train(job, folder, device="cpu"):
    """Train job["steps"] updates of job["batch_size"] fresh prompts; evaluate on the schedule.

    Job keys used besides core.setup's: batch_size, steps, data_stride, eval (a schedule plan),
    threads, probe (per-direction error at every evaluation), loss_log (train_loss.npy),
    final_tests (final.pt, held-out errors and per-direction error), heldout_contexts.
    """
    batch, steps = job["batch_size"], job["steps"]
    run = core.setup(job, device)
    torch.set_num_threads(job.get("threads", 2))
    run.seeds["data_seed"] = data_seed(job["seed"], job["data_stride"])
    points = set(schedule(batch, steps, job["eval"]))
    losses = np.full(steps, np.nan, dtype=np.float32) if job.get("loss_log") else None
    began, status, values, step = time.monotonic(), "completed", None, 0
    beat = folder / "heartbeat"
    beat.touch()
    last_beat = time.monotonic()
    with (folder / "metrics.jsonl").open("w") as log:
        for step in range(steps + 1):
            if time.monotonic() - last_beat > HEARTBEAT:
                beat.touch()
                last_beat = time.monotonic()
            if step in points:
                run.network.eval()
                values = evaluate(run.network, *run.validation)
                values.update(step=step, examples=step * batch, seconds=time.monotonic() - began)
                finite = all(math.isfinite(values[k]) for k in ("normalized_mse", "learned_fraction", "label_effect"))
                if finite and job.get("probe"):
                    values["direction_error"] = core.finite_or_none(
                        core.direction_errors(run.network, *run.probe, run.d, run.basis))
                row = values if finite else dict(step=step, examples=step * batch, nonfinite=True)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if not finite or values["normalized_mse"] > 50:
                    status = "diverged"
                    break
            if step == steps:
                break
            run.network.train()
            z, y, _ = core.prompts(batch, run.n, run.d, run.seeds["data_seed"] + step, device, run.kappa, run.rotate)
            run.optimizer.zero_grad(set_to_none=True)
            loss = .5 * (run.network(z) - y).square().mean() / run.d
            if not torch.isfinite(loss):
                status = "diverged"
                break
            loss.backward()
            run.optimizer.step()
            if losses is not None:
                losses[step] = float(loss.detach())
    if losses is not None:
        np.save(folder / "train_loss.npy", losses)
    record = dict(id=job["id"], status=status, steps=steps, last_step=step, batch_size=batch,
                  examples=steps * batch, host=socket.gethostname().split(".")[0],
                  device=torch.cuda.get_device_name() if device == "cuda" else "cpu", torch=torch.__version__,
                  threads=torch.get_num_threads(), source=job["source"], seconds=time.monotonic() - began)
    if status == "completed":
        record.update(validation=values["normalized_mse"], learned_fraction=values["learned_fraction"])
        if job.get("final_tests"):
            network = run.network
            torch.save(dict(model=network.state_dict(), optimizer=run.optimizer.state_dict(), step=steps),
                       folder / "final.pt")
            network.eval()
            record["heldout"] = core.heldout(network, run.kappa, device, folder, run.d, run.n, run.rotate,
                                             job.get("heldout_contexts"))
            record["per_direction"] = core.finite_or_none(
                core.per_direction(network, run.kappa, device, run.d, run.n, run.rotate))
            valid = [e for e in record["per_direction"] if e is not None]
            record["equal_weight"] = sum(valid) / len(valid) if len(valid) == run.d else None
    return record
