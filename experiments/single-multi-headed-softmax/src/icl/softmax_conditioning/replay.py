"""Regenerate a finished run's metrics at every update (or any spacing) over a stretch of training.

Runs are deterministic. A replay starts from the run's latest checkpoint at or before `start` (or from
its initial weights), retrains on the same minibatches with core.update, and evaluates with core.measure,
exactly as training did. Rows at updates the run itself evaluated must equal its metrics.jsonl; the
replay checks this and reports the largest difference (it should be 0.0).

  PYTHONPATH=src python -m icl.softmax_conditioning.replay <run folder> <start> <stop> [every] [cuda|cpu]

writes <run folder>/replay_<start>_<stop>_every<every>.jsonl. Needs the run's job.json (written by the
scaling supervisor) and the same device type the run used.
"""
import os

# The trials ran with these settings; cuBLAS can pick different kernels without them.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import sys
import time
from pathlib import Path

import torch

from icl.softmax_conditioning import core

COMPARED = ("normalized_mse", "learned_fraction", "label_effect", "bayes_mse", "baseline_mse")


def checkpoint_before(folder, start):
    """Path and update of the latest checkpoint at or before `start`, or (None, 0)."""
    found = sorted((int(p.stem[4:]), p) for p in (folder / "checkpoints").glob("step*.pt"))
    found = [(step, p) for step, p in found if step <= start]
    return (found[-1][1], found[-1][0]) if found else (None, 0)


def difference(row, logged):
    """Largest absolute difference between a replayed row and the logged row of the same update."""
    if "nonfinite" in row or "nonfinite" in logged:
        return 0.0 if ("nonfinite" in row) == ("nonfinite" in logged) else float("inf")
    gaps = [abs(row[k] - logged[k]) for k in COMPARED if k in logged]
    a, b = row.get("direction_error") or [], logged.get("direction_error") or []
    if len(a) != len(b):
        return float("inf")
    gaps += [abs(x - y) if x is not None and y is not None else (0.0 if x is y else float("inf")) for x, y in zip(a, b)]
    return max(gaps, default=0.0)


def replay(folder, start, stop, every=1, device="cuda"):
    """(rows, largest difference from the logged rows or None if none overlap)."""
    folder = Path(folder)
    job = json.loads((folder / "job.json").read_text())
    run = core.setup(job, device)
    path, step0 = checkpoint_before(folder, start)
    if path is not None:
        state = torch.load(path, map_location=device, weights_only=False)
        run.network.load_state_dict(state["model"])
        run.optimizer.load_state_dict(state["optimizer"])
        assert state["step"] == step0, (path, state["step"])
    began, rows = time.monotonic(), []
    for step in range(step0, stop + 1):
        if step >= start and (step - start) % every == 0:
            values, finite = core.measure(run, step, began)
            rows.append(values if finite else dict(step=step, nonfinite=True))
            if not finite:
                break
        if step == stop:
            break
        if core.update(run, step) is None:
            rows.append(dict(step=step + 1, nonfinite=True))
            break
    logged = {r["step"]: r for r in map(json.loads, (folder / "metrics.jsonl").open())}
    gaps = [difference(r, logged[r["step"]]) for r in rows if r["step"] in logged]
    with (folder / f"replay_{start}_{stop}_every{every}.jsonl").open("w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    return rows, (max(gaps) if gaps else None)


if __name__ == "__main__":
    args = sys.argv[1:]
    folder, start, stop = Path(args[0]), int(args[1]), int(args[2])
    every = int(args[3]) if len(args) > 3 else 1
    device = args[4] if len(args) > 4 else "cuda"
    rows, worst = replay(folder, start, stop, every, device)
    print(f"{len(rows)} rows, updates {rows[0]['step']}..{rows[-1]['step']}; largest difference from the logged rows: {worst}")
