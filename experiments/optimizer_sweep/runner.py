"""Train the optimizer sweep chunk by chunk; resumable, one .npz per chunk.

    python runner.py run --output DIR [--preset full|smoke] [--device cuda]
    python runner.py status --output DIR [--preset full|smoke]
    python runner.py benchmark [--device cpu] [--optimizer adamw] [--steps 300]

Results go to DIR/<sweep_id>/chunks/<chunk>.npz, where sweep_id hashes the
settings and every source file, so changed code never mixes with old results.
An interrupted chunk resumes from DIR/<sweep_id>/chunks/<chunk>.partial.pt and
produces the same result as an uninterrupted run on the same device.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Deterministic cuBLAS must be configured before CUDA initializes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NANDAN = HERE.parent / "linear_attention_analytics"
sys.path.insert(0, str(NANDAN))
sys.path.insert(0, str(HERE))

from experiment import context_prefix, prompts  # noqa: E402  (Nandan's data code, unchanged)
from batched import PromptSet, make_optimizer, measure, predict  # noqa: E402
from grid import HYPERPARAMETERS, PRESETS, Chunk, Settings, chunks, eval_steps  # noqa: E402

SOURCES = [HERE / "grid.py", HERE / "batched.py", HERE / "runner.py",
           NANDAN / "experiment.py", NANDAN / "model.py"]
SET_NAMES = ("train", "validation", "test")


def configure_torch(device: str, threads: int) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")


def source_hashes() -> dict:
    return {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}


def sweep_id(settings: Settings) -> str:
    blob = json.dumps({"settings": settings.to_json(), "sources": source_hashes()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def git_commit() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "."))}


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(device)
    return f"cpu ({platform.processor() or platform.machine()})"


def metric_names(settings: Settings) -> list[str]:
    names = []
    for name in SET_NAMES:
        names += [f"{name}_risk", f"{name}_alpha"]
    for n in settings.context_lengths:
        names += [f"context{n}_risk", f"context{n}_alpha"]
    names += ["batch_risk_mean", "batch_risk_max"]
    names += [f"norm_{m}" for m in "qkv"] + [f"update_norm_{m}" for m in "qkv"]
    return names


class SeedData:
    """All prompts for one seed, built with Nandan's `prompts` and seed offsets."""

    def __init__(self, settings: Settings, seed: int, device: str, dtype=torch.float32):
        s = settings
        train_x, train_y = prompts(s.dimension, s.train_context, s.train_prompts, seed)
        self.train = PromptSet(train_x, train_y, device, dtype)
        self.order = torch.randint(s.train_prompts, (s.updates, s.batch_size),
                                   generator=torch.Generator().manual_seed(800000 + seed)).to(device)
        self.sets = {
            "train": PromptSet(train_x[:s.train_eval_prompts], train_y[:s.train_eval_prompts], device, dtype),
            "validation": PromptSet(*prompts(s.dimension, s.train_context, s.validation_prompts,
                                             100000 + seed), device, dtype),
            # New offset; Nandan's study uses seed, 1e5, 3e5, 8e5 and 9.1e5 offsets.
            "test": PromptSet(*prompts(s.dimension, s.train_context, s.test_prompts,
                                       500000 + seed), device, dtype),
        }
        long_x, long_y = prompts(s.dimension, s.context_maximum, s.context_prompts, 910000 + seed)
        for n in s.context_lengths:
            self.sets[f"context{n}"] = PromptSet(context_prefix(long_x, n), long_y, device, dtype)
        # Nandan's LinearAttention(d, 1, eps, 300000 + seed): Q, K, V = eps * randn(D, D).
        generator = torch.Generator().manual_seed(300000 + seed)
        D = s.dimension + 1
        self.base = torch.stack([torch.randn(D, D, generator=generator) for _ in range(3)]).to(device, dtype)

    def zero_predictor_risk(self) -> dict:
        return {name: float(p.target.square().mean() / p.dimension) for name, p in self.sets.items()}


def _atomic_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_torch(path: Path, obj) -> None:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    _atomic_bytes(path, buffer.getvalue())


def run_chunk(settings: Settings, chunk: Chunk, folder: Path, *, device: str = "cpu",
              dtype=torch.float32, checkpoint_seconds: float = 600.0,
              stop_after: int | None = None, data: SeedData | None = None,
              log=print) -> Path | None:
    """Train one chunk. Returns the result path, or None if stopped early."""
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / f"{chunk.name}.npz"
    partial = folder / f"{chunk.name}.partial.pt"
    if result.exists():
        return result
    started = time.monotonic()
    data = data or SeedData(settings, chunk.seed, device, dtype)
    runs = chunk.runs(settings)
    R, d = len(runs), settings.dimension
    epsilon = torch.tensor([r["epsilon"] for r in runs], dtype=dtype, device=device)
    params = epsilon.reshape(-1, 1, 1, 1) * data.base
    optimizer = make_optimizer(chunk.optimizer, params, runs)
    steps = eval_steps(settings.updates, settings.eval_points)
    names = metric_names(settings)
    metrics = {name: np.full((len(steps), R), np.nan, dtype=np.float32) for name in names}
    trajectory = np.full((len(steps), R) + tuple(params.shape[1:]), np.nan, dtype=np.float32)
    alive = torch.ones(R, dtype=torch.bool, device=device)
    diverged = torch.full((R,), -1, dtype=torch.long, device=device)
    loss_sum = torch.zeros(R, dtype=torch.float64, device=device)
    loss_max = torch.full((R,), -math.inf, dtype=dtype, device=device)
    loss_count = torch.zeros(R, dtype=torch.long, device=device)
    previous = params.clone()
    start, next_eval = 0, 0
    if partial.exists():
        state = torch.load(partial, map_location=device, weights_only=False)
        if state["chunk"] != chunk.name or state["settings"] != settings.to_json():
            raise RuntimeError(f"{partial} belongs to different settings")
        params, previous = state["params"], state["previous"]
        optimizer.load_state_dict(state["optimizer"])
        alive, diverged = state["alive"], state["diverged"]
        loss_sum, loss_max, loss_count = state["loss_sum"], state["loss_max"], state["loss_count"]
        metrics, trajectory = state["metrics"], state["trajectory"]
        start, next_eval = state["step"], state["next_eval"]
        log(f"{chunk.name}: resuming at step {start}")

    def record(index: int) -> None:
        dead = ~alive.cpu().numpy()
        values = {}
        for name, prompt_set in data.sets.items():
            values[f"{name}_risk"], values[f"{name}_alpha"] = measure(params, prompt_set)
        count = loss_count.clamp(min=1)
        values["batch_risk_mean"] = torch.where(loss_count > 0, loss_sum / count, math.nan)
        values["batch_risk_max"] = torch.where(loss_count > 0, loss_max, math.nan)
        norms = torch.linalg.matrix_norm(params)                    # [R,3]
        updates = torch.linalg.matrix_norm(params - previous)
        for i, m in enumerate("qkv"):
            values[f"norm_{m}"] = norms[:, i]
            values[f"update_norm_{m}"] = updates[:, i] if index else torch.full_like(norms[:, i], math.nan)
        for name in names:
            row = values[name].float().cpu().numpy()
            row[dead] = np.nan
            metrics[name][index] = row
        snapshot = params.float().cpu().numpy()
        snapshot[dead] = np.nan
        trajectory[index] = snapshot
        loss_sum.zero_()
        loss_max.fill_(-math.inf)
        loss_count.zero_()

    def save_partial(step: int) -> None:
        _atomic_torch(partial, {
            "chunk": chunk.name, "settings": settings.to_json(), "step": step, "next_eval": next_eval,
            "params": params, "previous": previous, "optimizer": optimizer.state_dict(),
            "alive": alive, "diverged": diverged, "loss_sum": loss_sum, "loss_max": loss_max,
            "loss_count": loss_count, "metrics": metrics, "trajectory": trajectory})

    if start == 0 and next_eval == 0:
        record(0)
        next_eval = 1
    last_checkpoint = time.monotonic()
    for t in range(start + 1, settings.updates + 1):
        features, target = data.train.subset(data.order[t - 1])
        live = params.detach().requires_grad_(True)
        per_run = 0.5 * (predict(live, features) - target).square().mean(dim=1)
        (grad,) = torch.autograd.grad(per_run.sum(), live)
        with torch.no_grad():
            old_state = dict(optimizer.state)
            updated = optimizer.step(params, grad)
            mse = 2 * per_run.detach()
            ok = (torch.isfinite(mse) & (mse <= settings.divergence_loss)
                  & torch.isfinite(updated).flatten(1).all(dim=1))
            keep = alive & ok
            diverged = torch.where(alive & ~ok, t, diverged)
            alive = keep
            mask = keep.reshape(-1, 1, 1, 1)
            previous = params
            params = torch.where(mask, updated, params)
            for name, value in optimizer.state.items():
                optimizer.state[name] = torch.where(mask, value, old_state[name])
            risk = mse / d
            loss_sum += torch.where(keep, risk, 0).double()
            loss_max = torch.where(keep, torch.maximum(loss_max, risk), loss_max)
            loss_count += keep.long()
            if next_eval < len(steps) and t == steps[next_eval]:
                record(next_eval)
                next_eval += 1
        if stop_after is not None and t - start >= stop_after:
            save_partial(t)
            log(f"{chunk.name}: stopped at step {t}")
            return None
        if time.monotonic() - last_checkpoint > checkpoint_seconds and t < settings.updates:
            save_partial(t)
            last_checkpoint = time.monotonic()
            log(f"{chunk.name}: step {t}/{settings.updates}, checkpointed")

    arrays = {"steps": steps, "params": trajectory, "diverged_step": diverged.cpu().numpy()}
    arrays.update({f"metric_{name}": value for name, value in metrics.items()})
    for field in HYPERPARAMETERS + ("epsilon", "combo_index"):
        arrays[f"run_{field}"] = np.array([r[field] for r in runs], dtype=np.float64)
    arrays["run_optimizer"] = np.array([r["optimizer"] for r in runs])
    arrays["run_seed"] = np.array([r["seed"] for r in runs], dtype=np.int64)
    meta = {"chunk": chunk.name, "optimizer": chunk.optimizer, "seed": chunk.seed,
            "settings": settings.to_json(), "sweep_id": sweep_id(settings),
            "zero_predictor_risk": data.zero_predictor_risk(), "device": device_name(device),
            "torch": torch.__version__, "python": platform.python_version(), "git": git_commit(),
            "sources": source_hashes(), "seconds": time.monotonic() - started,
            "runs": R, "diverged_runs": int((diverged >= 0).sum())}
    arrays["meta"] = np.array(json.dumps(meta))
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    _atomic_bytes(result, buffer.getvalue())
    partial.unlink(missing_ok=True)
    log(f"{chunk.name}: done, {R} runs, {meta['diverged_runs']} diverged, {meta['seconds']:.0f}s")
    return result


def sweep_folder(output: Path, settings: Settings) -> Path:
    folder = Path(output) / sweep_id(settings)
    folder.mkdir(parents=True, exist_ok=True)
    info = folder / "sweep.json"
    if not info.exists():
        _atomic_bytes(info, (json.dumps({"sweep_id": sweep_id(settings), "settings": settings.to_json(),
                                         "sources": source_hashes(), "git": git_commit(),
                                         "chunks": [c.name for c in chunks(settings)],
                                         "runs": sum(len(c.combos) for c in chunks(settings))
                                         * len(settings.epsilons)},
                                        indent=2) + "\n").encode())
    return folder


def status(output: Path, settings: Settings) -> dict:
    folder = Path(output) / sweep_id(settings) / "chunks"
    done, partial, todo, devices = [], [], [], {}
    for chunk in chunks(settings):
        if (folder / f"{chunk.name}.npz").exists():
            done.append(chunk.name)
            with np.load(folder / f"{chunk.name}.npz") as f:
                devices.setdefault(chunk.seed, set()).add(json.loads(str(f["meta"]))["device"])
        elif (folder / f"{chunk.name}.partial.pt").exists():
            partial.append(chunk.name)
        else:
            todo.append(chunk.name)
    mixed = {seed: sorted(d) for seed, d in devices.items() if len(d) > 1}
    return {"sweep_id": sweep_id(settings), "done": done, "partial": partial, "todo": todo,
            "mixed_devices": mixed}


def run_all(output: Path, settings: Settings, *, device: str, only: str | None,
            checkpoint_seconds: float) -> None:
    folder = sweep_folder(output, settings) / "chunks"
    selected = [c for c in chunks(settings) if only is None or fnmatch.fnmatch(c.name, only)]
    print(f"sweep {sweep_id(settings)}: {len(selected)} chunks on {device_name(device)}", flush=True)
    data, data_seed = None, None
    for chunk in selected:
        if (folder / f"{chunk.name}.npz").exists():
            continue
        if data_seed != chunk.seed:
            data, data_seed = SeedData(settings, chunk.seed, device), chunk.seed
        run_chunk(settings, chunk, folder, device=device, data=data,
                  checkpoint_seconds=checkpoint_seconds, log=lambda m: print(m, flush=True))
    report = status(output, settings)
    print(f"{len(report['done'])} chunks done, {len(report['todo']) + len(report['partial'])} remaining")
    if report["mixed_devices"]:
        print(f"WARNING: a seed's chunks ran on different devices: {report['mixed_devices']}")


def benchmark(settings: Settings, optimizer: str, steps: int, device: str) -> dict:
    """Time `steps` updates of the largest chunk for one optimizer, with evaluations."""
    chunk = max((c for c in chunks(settings) if c.optimizer == optimizer), key=lambda c: len(c.combos))
    bench = Settings(**{**settings.__dict__, "updates": steps,
                        "eval_points": max(2, int(settings.eval_points * steps / settings.updates))})
    import tempfile
    data = SeedData(bench, chunk.seed, device)
    with tempfile.TemporaryDirectory() as tmp:
        start = time.monotonic()
        run_chunk(bench, chunk, Path(tmp), device=device, data=data, checkpoint_seconds=1e9, log=lambda m: None)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        seconds = time.monotonic() - start
    per_step = seconds / steps
    runs = len(chunk.runs(settings))
    return {"optimizer": optimizer, "chunk_runs": runs, "seconds_per_update": per_step,
            "projected_chunk_hours": per_step * settings.updates / 3600}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "status", "benchmark"):
        p = sub.add_parser(name)
        p.add_argument("--preset", choices=sorted(PRESETS), default="full")
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--threads", type=int, default=4)
        if name in ("run", "status"):
            p.add_argument("--output", required=True, type=Path)
        if name == "run":
            p.add_argument("--only", help="glob over chunk names, e.g. 'adam-seed10-*'")
            p.add_argument("--checkpoint-minutes", type=float, default=10.0)
        if name == "benchmark":
            p.add_argument("--optimizer", default="all")
            p.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    settings = PRESETS[args.preset]()
    configure_torch(args.device, args.threads)
    if args.command == "run":
        run_all(args.output, settings, device=args.device, only=args.only,
                checkpoint_seconds=args.checkpoint_minutes * 60)
    elif args.command == "status":
        print(json.dumps(status(args.output, settings), indent=2))
    else:
        names = ("sgd", "adam", "adamw", "muon") if args.optimizer == "all" else (args.optimizer,)
        total = 0.0
        for name in names:
            result = benchmark(settings, name, args.steps, args.device)
            n = sum(1 for c in chunks(settings) if c.optimizer == name)
            total += result["projected_chunk_hours"] * n
            print(json.dumps(result), flush=True)
        print(f"projected total for {args.preset} ({', '.join(names)}): {total:.2f} h "
              f"on {device_name(args.device)} (upper bound: every chunk timed at the largest size)")


if __name__ == "__main__":
    main()
