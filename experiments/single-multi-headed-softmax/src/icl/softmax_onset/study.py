"""Shared, resumable pilot and d/N axes for the one-layer softmax model."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from icl.experiments.resources import gpu_reservation
from icl.registry import artifact_root, atomic_json, lease
from .train import identity, run

REPO = Path(__file__).resolve().parents[3]
PLAN = REPO / "studies/softmax-onset/plan.json"


def recipe(plan: dict, name: str, rate: float, d: int, n: int, seed: int,
           device: str = "cuda") -> dict:
    """All optimizers share prompts, batch size, architecture and evaluation."""
    optimizer = dict(name=name, lr=rate)
    if name == "muon":
        optimizer["aux_lr"] = plan["muon_aux_lr"]
    return dict(d=d, N=n, width=plan["width"], heads=plan["heads"],
                init=plan["initialization_std"], model_seed=300000 + seed,
                data_seed=10000000 + seed * (plan["steps"] + 1),
                evaluation_seed=900000 + seed * 10000 + d * 100 + n,
                batch_size=plan["batch_size"],
                evaluation_prompts=plan["evaluation_prompts"],
                cores=plan["cores"], steps=plan["steps"],
                eval_every=plan["eval_every"], device=device, optimizer=optimizer)


def _add(entries: dict, phase: str, config: dict) -> None:
    key, _ = identity(config)
    if key not in entries:
        entries[key] = dict(run_id=key, phase=phase, config=config)


def resolve() -> dict:
    """Freeze the pilot manifest before a compute reservation is acquired."""
    root = artifact_root()
    folder = root / "softmax-onset"
    folder.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text())
    path = folder / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["plan"] != plan:
            raise RuntimeError("Frozen study plan changed")
        for entry in manifest["runs"]:
            if identity(entry["config"])[0] != entry["run_id"]:
                raise RuntimeError("Frozen training source changed")
        return manifest
    entries = {}
    for name, rates in plan["learning_rates"].items():
        for rate in rates:
            for d, n in plan["pilot_anchors"]:
                _add(entries, "pilot", recipe(plan, name, rate, d, n, plan["pilot_seed"]))
    manifest = dict(plan=plan, runs=list(entries.values()), locked_rates=None)
    atomic_json(path, manifest)
    return manifest


def _metrics(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def lock_rates(manifest: dict) -> dict:
    """Select each optimizer's rate using only pilot seed and both anchors."""
    plan = manifest["plan"]
    root = artifact_root()
    rankings = {}
    selected = {}
    for name, rates in plan["learning_rates"].items():
        candidates = []
        for rate in rates:
            anchor_scores = []
            for entry in manifest["runs"]:
                c = entry["config"]
                if entry["phase"] != "pilot" or c["optimizer"]["name"] != name or c["optimizer"]["lr"] != rate:
                    continue
                folder = root / "runs" / entry["run_id"]
                if (folder / "diverged.json").exists():
                    break
                rows = _metrics(folder / "metrics.jsonl")
                rows = [r for r in rows if r["step"] <= plan["pilot_steps"]]
                if not rows or rows[-1]["step"] != plan["pilot_steps"]:
                    break
                times = np.array([r["step"] for r in rows])
                learned = np.array([r["learned_fraction"] for r in rows])
                # AUC rewards earlier learning; late score guards a noisy spike.
                score = float(.7 * np.trapezoid(learned, times) / times[-1] + .3 * learned[-1])
                anchor_scores.append(score)
            valid = len(anchor_scores) == len(plan["pilot_anchors"])
            candidates.append(dict(lr=rate, score=float(np.mean(anchor_scores)) if valid else None,
                                   anchor_scores=anchor_scores))
        good = [x for x in candidates if x["score"] is not None]
        if not good or max(x["score"] for x in good) <= .1:
            raise RuntimeError(f"No convincing {name} pilot at both anchors; inspect curves before axes")
        selected[name] = max(good, key=lambda x: x["score"])["lr"]
        rankings[name] = candidates
    result = dict(selected=selected, rankings=rankings, selection="pilot AUC and final Bayes-relative improvement")
    path = root / "softmax-onset" / "locked-rates.json"
    if path.exists() and json.loads(path.read_text()) != result:
        raise RuntimeError("Previously locked learning rates changed")
    atomic_json(path, result)
    return result


def resolve_axes(manifest: dict, rates: dict) -> dict:
    if manifest["locked_rates"] is not None:
        if manifest["locked_rates"] != rates["selected"]:
            raise RuntimeError("Main study has different locked rates")
        return manifest
    plan = manifest["plan"]
    entries = {e["run_id"]: e for e in manifest["runs"]}
    cells = {(d, plan["dimension_sweep_N"]) for d in plan["dimension_sweep"]}
    cells.update((plan["context_sweep_d"], n) for n in plan["context_sweep"])
    for name, rate in rates["selected"].items():
        for d, n in sorted(cells):
            for seed in plan["main_seeds"]:
                _add(entries, "axes", recipe(plan, name, rate, d, n, seed))
    manifest = dict(manifest, runs=list(entries.values()), locked_rates=rates["selected"])
    atomic_json(artifact_root() / "softmax-onset" / "manifest.json", manifest)
    return manifest


def run_phase(phase: str) -> Path:
    if phase not in ("pilot", "axes"):
        raise ValueError("phase must be pilot or axes")
    if not os.environ.get("ICL_ARTIFACT_ROOT"):
        raise RuntimeError("Set ICL_ARTIFACT_ROOT to the shared absolute artifact directory")
    root = artifact_root()
    folder = root / "softmax-onset"
    with lease(folder / "queue.lock"):
        manifest = resolve()
        if phase == "axes":
            manifest = resolve_axes(manifest, lock_rates(manifest))
        # The shared launcher refuses an occupied GPU, including notebook use.
        with gpu_reservation(root, folder, cores=manifest["plan"]["cores"]) as allocation:
            for index, entry in enumerate(manifest["runs"]):
                if entry["phase"] != phase:
                    continue
                if identity(entry["config"])[0] != entry["run_id"]:
                    raise RuntimeError("Source changed while the queue was active")
                target = manifest["plan"]["pilot_steps"] if phase == "pilot" else entry["config"]["steps"]
                checkpoint = root / "runs" / entry["run_id"] / "latest.pt"
                completed = 0
                if checkpoint.exists():
                    import torch
                    completed = torch.load(checkpoint, map_location="cpu", weights_only=False)["step"]
                if completed < target:
                    run(entry["config"], allocation, stop_after=target - completed)
                atomic_json(folder / f"{phase}-progress.json",
                            dict(index=index + 1, total=len(manifest["runs"]), run_id=entry["run_id"]))
        if phase == "pilot":
            lock_rates(manifest)
    return folder


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m icl.softmax_onset.study pilot|axes")
    print(run_phase(sys.argv[1]), flush=True)
