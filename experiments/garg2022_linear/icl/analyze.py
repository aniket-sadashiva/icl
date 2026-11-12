"""Figure 3 style linearity and query-gradient probes."""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .evaluate import restore, summarize
from .io import atomic_json
from .tasks import sample_prompt


def analyze(checkpoint, output, device="cuda", prompts=1280, batch_size=64):
    torch.set_num_threads(4)
    config, model, step = restore(checkpoint, device)
    if config.task != "linear":
        raise ValueError("These probes are defined for a linear-trained model")
    # Query gradients must use an attention kernel supporting backward on this device.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(config.points):
        generator = torch.Generator(device=device).manual_seed(271828 + k)
        cos_true, cos_projected = [], []
        for start in range(0, prompts, batch_size):
            batch = min(batch_size, prompts - start)
            xs, ys, function = sample_prompt("linear", batch, k + 1, config.dimension, device, generator)
            xs.requires_grad_(True)
            # Keep ys detached: the query label must not participate in this gradient.
            prediction = model(xs, ys)[:, -1]
            gradient = torch.autograd.grad(prediction.sum(), xs)[0][:, -1]
            w = function["w"]
            if k:
                fit = torch.linalg.lstsq(xs.detach()[:, :-1].double().cpu(),
                    ys[:, :-1].double().cpu().unsqueeze(-1), driver="gelsd").solution.squeeze(-1).to(device).float()
            else:
                fit = torch.zeros_like(w)
            cos_true.extend(F.cosine_similarity(gradient, w).detach().cpu().tolist())
            cos_projected.extend(F.cosine_similarity(gradient, fit).detach().cpu().tolist())
        rows.append({"context": k, "true_weight": summarize(cos_true),
                     "projected_weight": summarize(cos_projected) if k else None})
    atomic_json(output / "gradients.json", {"checkpoint_step": step, "rows": rows,
                "note": "Projected gradient cosine is undefined at k=0; reported as null."})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["context"] for r in rows], [r["true_weight"]["mean"] for r in rows], label="gradient vs true w")
    ax.plot([r["context"] for r in rows[1:]], [r["projected_weight"]["mean"] for r in rows[1:]], label="gradient vs projected w")
    ax.set(xlabel="In-context examples", ylabel="Mean cosine similarity", ylim=(-0.1, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "gradients.png", dpi=180)
    fig.savefig(output / "gradients.pdf")
    plt.close(fig)
    # Fix each prompt while varying just its final query along a random direction.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    curves = {}
    for ax, k in zip(axes, (config.dimension // 2, config.dimension, 2 * config.dimension)):
        generator = torch.Generator(device=device).manual_seed(161803 + k)
        xs, ys, function = sample_prompt("linear", 1, k + 1, config.dimension, device, generator)
        direction = torch.randn(config.dimension, device=device, generator=generator)
        direction = direction / direction.norm()
        distances = torch.linspace(-20, 20, 161, device=device)
        inputs = xs.expand(len(distances), -1, -1).clone()
        labels = ys.expand(len(distances), -1).clone()
        inputs[:, -1] = distances[:, None] * direction
        with torch.no_grad():
            predictions = model(inputs, labels)[:, -1]
        w = function["w"][0]
        projected = torch.linalg.lstsq(xs[0, :-1].double().cpu(), ys[0, :-1].double().cpu(), driver="gelsd").solution.to(device).float()
        truth = distances * (w * direction).sum()
        projection = distances * (projected * direction).sum()
        curves[str(k)] = {"distance": distances.cpu().tolist(), "prediction": predictions.cpu().tolist(),
                          "truth": truth.cpu().tolist(), "projected_truth": projection.cpu().tolist()}
        ax.plot(distances.cpu(), predictions.cpu(), label="transformer")
        ax.plot(distances.cpu(), truth.cpu(), label="true function")
        ax.plot(distances.cpu(), projection.cpu(), linestyle="--", label="projected function")
        ax.set(title=f"{k} examples", xlabel="Distance along query direction")
    axes[0].set_ylabel("Function value")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "linearity.png", dpi=180)
    fig.savefig(output / "linearity.pdf")
    plt.close(fig)
    atomic_json(output / "linearity.json", {"checkpoint_step": step, "curves": curves})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompts", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    analyze(args.checkpoint, args.output, args.device, args.prompts, args.batch_size)


if __name__ == "__main__":
    main()
