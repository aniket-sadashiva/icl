import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .baselines import default_baselines, predict
from .config import Config
from .io import atomic_json, load_checkpoint
from .model import InContextTransformer
from .tasks import SHIFTS, sample_prompt, shift_normalizer, shift_prompt, variance


def summarize(errors, trials=1000, seed=0):
    """Mean and percentile bootstrap 90% CI over independent prompts."""
    array = np.asarray(errors, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, trials, 100):
        indices = rng.integers(len(array), size=(min(100, trials - start), len(array)))
        means.extend(array[indices].mean(axis=1))
    low, high = np.quantile(means, [0.05, 0.95])
    return {"mean": float(array.mean()), "ci90_low": float(low), "ci90_high": float(high), "prompts": len(array)}


def restore(checkpoint, device):
    state = load_checkpoint(checkpoint)
    config = Config(**state["config"])
    model = InContextTransformer(config.dimension, config.points, config.size).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return config, model, state["step"]


def evaluate(checkpoint, output, *, device="cuda", prompts=1280, batch_size=64,
             shifts=("iid",), contexts=None, baselines=None, seed=314159, bootstrap=1000,
             task=None, nn_steps=5000):
    if min(prompts, batch_size, bootstrap) < 1:
        raise ValueError("prompts, batch_size, and bootstrap must be positive")
    torch.set_num_threads(4)
    config, model, step = restore(checkpoint, device)
    task = task or config.task
    baselines = default_baselines(task) if baselines is None else baselines
    if task != "linear" and any(shift != "iid" for shift in shifts):
        raise ValueError("Distribution shifts are defined for linear regression")
    contexts = list(range(config.points)) if contexts is None else sorted(set(contexts))
    if not contexts or min(contexts) < 0 or max(contexts) >= config.points:
        raise ValueError("Context lengths must fit the model's position embeddings")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for shift in shifts:
        rows, all_errors = [], {}
        for k in contexts:
            if shift == "orthogonal" and k >= config.dimension:
                continue
            # Fresh RNG independent of training. Reset per shift enables paired comparisons.
            generator = torch.Generator(device=device).manual_seed(seed + k * 100_003)
            errors = {name: [] for name in ["transformer", *baselines]}
            normalizer = shift_normalizer(shift, config.dimension) if task == "linear" else variance(task, config.dimension, config.sparsity)
            for start in range(0, prompts, batch_size):
                batch = min(batch_size, prompts - start)
                xs, ys, function = sample_prompt(task, batch, k + 1, config.dimension, device, generator,
                    sparsity=config.sparsity, hidden=config.hidden, depth=config.depth)
                if task == "linear":
                    xs, ys, function = shift_prompt(xs, function, shift, generator)
                with torch.no_grad():
                    predictions = {"transformer": model(xs, ys)[:, -1]}
                    for name in baselines:
                        predictions[name] = predict(name, xs, ys, nn_steps=nn_steps, seed=seed + k + start)
                for name, prediction in predictions.items():
                    errors[name].extend(((prediction - ys[:, -1]).square() / normalizer).cpu().tolist())
            row = {"context": k, "estimators": {name: summarize(values, bootstrap, seed + k) for name, values in errors.items()}}
            rows.append(row)
            all_errors.update({f"{name}__k{k}": np.asarray(values) for name, values in errors.items()})
            print(json.dumps({"shift": shift, "context": k, "transformer_error": row["estimators"]["transformer"]["mean"]}), flush=True)
        tag = shift.replace(":", "_")
        result = {"trained_task": config.task, "evaluation_task": task, "dimension": config.dimension,
                  "checkpoint_step": step, "checkpoint": str(Path(checkpoint).resolve()),
                  "paper_budget_complete": step == config.steps == 500_000,
                  "shift": shift, "seed": seed, "bootstrap_trials": bootstrap, "ci": "90% percentile bootstrap",
                  "config": state_config(config), "rows": rows, "updated_unix": time.time()}
        np.savez_compressed(output / f"{tag}_errors.npz", **all_errors)
        plot_curve(result, output / f"{tag}.png")
        # Commit the completion marker only after every evaluation artifact exists.
        atomic_json(output / f"{tag}.json", result)


def state_config(config):
    from dataclasses import asdict
    return asdict(config)


def plot_curve(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(7, 4.5))
    for estimator in result["rows"][0]["estimators"]:
        xs = [row["context"] for row in result["rows"]]
        means = [row["estimators"][estimator]["mean"] for row in result["rows"]]
        low = [row["estimators"][estimator]["ci90_low"] for row in result["rows"]]
        high = [row["estimators"][estimator]["ci90_high"] for row in result["rows"]]
        line, = axis.plot(xs, means, label=estimator.replace("_", " "))
        axis.fill_between(xs, low, high, alpha=0.15, color=line.get_color())
    axis.axhline(1, color="gray", linestyle="--", label="zero predictor (population)")
    axis.set(xlabel="In-context examples", ylabel="Normalized squared error",
             title=f"{result['evaluation_task']}, {result['shift']}; step {result['checkpoint_step']:,}")
    axis.legend(fontsize=8)
    axis.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    fig.savefig(Path(path).with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompts", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--contexts", type=int, nargs="+")
    parser.add_argument("--shifts", nargs="+", default=["iid"], help="Use 'all' for all linear distribution shifts")
    parser.add_argument("--baselines", nargs="*")
    parser.add_argument("--task", choices=["linear", "sparse", "relu", "tree"])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--nn-steps", type=int, default=5000)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, device=args.device, prompts=args.prompts,
             batch_size=args.batch_size, shifts=SHIFTS if args.shifts == ["all"] else args.shifts,
             contexts=args.contexts, baselines=args.baselines, seed=args.seed, bootstrap=args.bootstrap,
             task=args.task, nn_steps=args.nn_steps)


if __name__ == "__main__":
    main()
