import argparse
from dataclasses import asdict
import json
import platform
from pathlib import Path
import signal
import time

import torch

from .config import Config
from .io import atomic_json, load_checkpoint, save_checkpoint
from .model import InContextTransformer
from .tasks import sample_function, sample_prompt, variance


def train(config, output, *, device="cuda", resume=False, stop_after=None, threads=4):
    torch.set_num_threads(threads)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly use --device cpu for smoke tests")
    torch.manual_seed(config.seed)
    if config.precision == "bf16" and device == "cpu":
        raise ValueError("Use fp32 for CPU validation")
    # Keep full IEEE float32 for the paper profile; bf16 is an explicit deviation.
    torch.set_float32_matmul_precision("highest")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint_latest.pt"
    if not resume and (checkpoint_path.exists() or (output / "train.jsonl").exists()):
        raise FileExistsError("Run already exists; use --resume or a new output directory")
    generator = torch.Generator(device=device).manual_seed(config.seed + 10_000)
    model = InContextTransformer(config.dimension, config.points, config.size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    start_step = 0
    if resume:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint["config"] != asdict(config):
            raise ValueError("Resume configuration differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        generator.set_state(checkpoint["data_rng"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    config.write(output / "config.json")
    atomic_json(output / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "authors_code_accessed": False,
    })
    # Pool construction has a separate RNG so resume exactly reconstructs it.
    pool_g = torch.Generator(device=device).manual_seed(config.seed + 20_000)
    weights = None
    prompt_pool = None
    if config.pool_functions:
        weights = sample_function("linear", config.pool_functions, config.dimension, device, pool_g)["w"]
    if config.pool_prompts:
        prompt_pool = sample_prompt("linear", config.pool_prompts, config.points, config.dimension, device, pool_g)[:2]
    stopped = False

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}

    def persist(step, status):
        save_checkpoint(checkpoint_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
            "config": asdict(config), "data_rng": generator.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
        })
        atomic_json(output / "status.json", {"status": status, "step": step, "total_steps": config.steps,
                    "checkpoint": str(checkpoint_path.resolve()), "updated_unix": time.time()})

    last_step = start_step
    started = time.monotonic()
    last_log = started
    window_losses = []
    limit = config.steps if stop_after is None else min(config.steps, start_step + stop_after)
    try:
        with (output / "train.jsonl").open("a", buffering=1) as log:
            for step in range(start_step, limit):
                active, points = config.stage(step)
                if prompt_pool is not None:
                    indices = torch.randint(config.pool_prompts, (config.batch_size,), device=device, generator=generator)
                    xs, ys = (part[indices] for part in prompt_pool)
                else:
                    function = None
                    if weights is not None:
                        indices = torch.randint(config.pool_functions, (config.batch_size,), device=device, generator=generator)
                        function = {"w": weights[indices]}
                    xs, ys, _ = sample_prompt(config.task, config.batch_size, points, config.dimension,
                        device, generator, active=active, function=function, sparsity=config.sparsity,
                        hidden=config.hidden, depth=config.depth)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                                    enabled=config.precision == "bf16"):
                    predictions = model(xs, ys)
                    loss = (predictions.float() - ys).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                loss.backward()
                optimizer.step()
                window_losses.append(loss.detach())
                last_step = step + 1
                if last_step % config.log_every == 0 or last_step == limit:
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    seconds_per_step = (now - last_log) / len(window_losses)
                    row = {"step": last_step, "active_dimension": active, "points": points,
                           "loss": torch.stack(window_losses).mean().item(),
                           "normalizer": variance(config.task, active, config.sparsity),
                           "seconds_per_step": seconds_per_step,
                           "remaining_hours": (config.steps - last_step) * seconds_per_step / 3600}
                    log.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                    atomic_json(output / "status.json", {"status": "training", **row, "updated_unix": time.time()})
                    window_losses.clear()
                    last_log = time.monotonic()
                if last_step % config.save_every == 0:
                    persist(last_step, "training")
                if stopped:
                    break
        persist(last_step, "trained" if last_step == config.steps else "interrupted" if stopped else "paused")
    except BaseException:
        # Preserve the last completed update when the process can still serialize.
        persist(last_step, "failed")
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return last_step == config.steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Stop after this many additional steps, for verification/benchmarking")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    train(Config.read(args.config), args.output, device=args.device, resume=args.resume,
          stop_after=args.stop_after, threads=args.threads)


if __name__ == "__main__":
    main()
