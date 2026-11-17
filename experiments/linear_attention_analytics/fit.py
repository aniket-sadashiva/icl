"""Fit the balanced one-head SGD gain equation to independently measured gain.

Only the effective starting factor and clock are fitted. The population
plateau 1/gamma_N and every context-risk prediction are fixed by the theory.
All figures are PNG files.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import torch

from experiment import Config, artifact_root, context_prefix, measure, prompts, run_id, run_spec
from model import LinearAttention

HERE = Path(__file__).resolve().parent


def gain(steps: np.ndarray, initial_factor: float, clock: float,
         dimension: int, train_context: int) -> np.ndarray:
    """Solve da/dm = clock*a²*(1-gamma_N*g*a³), alpha = g*a³."""
    steps = np.asarray(steps, dtype=float)
    if steps.ndim != 1 or len(steps) == 0 or np.any(np.diff(steps) < 0):
        raise ValueError("steps must be a nonempty increasing vector")
    g = math.sqrt(dimension / (dimension + 1))
    gamma = 1 + (dimension + 1) / train_context
    if steps[-1] == 0:
        return np.array([g * initial_factor**3])
    solution = solve_ivp(
        lambda _m, a: clock * a * a * (1 - gamma * g * a**3),
        (0, float(steps[-1])), [initial_factor], t_eval=steps,
        rtol=2e-8, atol=1e-10, max_step=25,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return g * solution.y[0]**3


def fit_gain(rows: list[dict], config: Config) -> dict[str, float | int]:
    """Fit a0 and clock to validation gain through a declared update."""
    selected = [row for row in rows if row["step"] <= config.fit_through_update]
    steps = np.array([row["step"] for row in selected], dtype=float)
    observed = np.array([row["alpha"] for row in selected], dtype=float)
    if len(steps) < 5 or steps[0] != 0:
        raise ValueError("Need at least five gain measurements beginning at step zero")

    def residual(log_parameters: np.ndarray) -> np.ndarray:
        predicted = gain(steps, *np.exp(log_parameters),
                         config.dimension, config.train_context)
        return predicted - observed

    optimum = least_squares(
        residual, np.log([.1, .03]),
        bounds=(np.log([1e-4, 1e-6]), np.log([2., 1.])), max_nfev=100,
    )
    a0, clock = np.exp(optimum.x)
    return {"initial_factor": float(a0), "clock": float(clock),
            "gain_rmse": float(np.sqrt(np.mean(optimum.fun**2))),
            "fitted_through_update": config.fit_through_update}


def half_gain_onset(rows: list[dict], threshold: float) -> dict:
    """Interpolate the first measured half-gain crossing; preserve censoring."""
    for left, right in zip(rows, rows[1:]):
        if left["alpha"] < threshold <= right["alpha"]:
            fraction = (threshold - left["alpha"]) / (right["alpha"] - left["alpha"])
            return {"status": "observed", "update": left["step"] +
                    fraction * (right["step"] - left["step"]),
                    "interval": [left["step"], right["step"]]}
    return {"status": "right_censored", "lower_bound": rows[-1]["step"]}


def _run_folder(config: Config, seed: int, epsilon: float) -> Path:
    return artifact_root() / "linear-head-handoff" / "runs" / run_id(run_spec(config, seed, epsilon))


def _baseline_plot(config: Config, records: dict, fits: dict, output: Path) -> None:
    gamma = 1 + (config.dimension + 1) / config.train_context
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for seed in config.seeds:
        rows = records[(seed, config.fit_initialization)]
        params = fits[str(seed)]
        selected = [row for row in rows if row["step"] <= config.fit_through_update]
        steps = np.array([row["step"] for row in selected], dtype=float)
        predicted = gain(steps, params["initial_factor"], params["clock"],
                         config.dimension, config.train_context)
        line, = axes[0].plot(steps, [row["alpha"] for row in selected],
                             label=f"Seed {seed}")
        axes[0].plot(steps, predicted, "--", color=line.get_color())
        axes[1].plot(steps, [row["risk"] for row in selected], color=line.get_color())
        baseline = selected[0]["zero_predictor_risk"]
        axes[1].plot(steps, baseline * (1 - 2*predicted + gamma*predicted**2),
                     "--", color=line.get_color())
    axes[0].set(title="Projected gain", xlabel="Training updates", ylabel="Gain α")
    axes[1].set(title="Matched-context error", xlabel="Training updates", ylabel="MSE / d")
    axes[0].legend(title="Solid: measured; dashed: fitted", fontsize=8)
    fig.savefig(output / "gain-fit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _onset_plot(config: Config, onsets: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    fit_range = {.01, .02, .04, .08}
    for seed in config.seeds:
        points = [(1/epsilon, onsets[str(seed)][str(epsilon)]["update"])
                  for epsilon in config.initializations
                  if onsets[str(seed)][str(epsilon)]["status"] == "observed"]
        points.sort()
        line, = ax.plot([p[0] for p in points], [p[1] for p in points],
                        "o", label=f"Seed {seed}")
        fitted = [(1/epsilon, onsets[str(seed)][str(epsilon)]["update"])
                  for epsilon in config.initializations if epsilon in fit_range
                  and onsets[str(seed)][str(epsilon)]["status"] == "observed"]
        if len(fitted) >= 3:
            slope, intercept = np.polyfit(*np.array(fitted).T, deg=1)
            x = np.linspace(min(p[0] for p in fitted), max(p[0] for p in fitted), 100)
            ax.plot(x, slope*x + intercept, "--", color=line.get_color())
        censored = [1/epsilon for epsilon in config.initializations
                    if onsets[str(seed)][str(epsilon)]["status"] == "right_censored"]
        for x in censored:
            ax.plot(x, config.updates, "^", color=line.get_color())
    ax.set(title="Half-gain onset versus inverse initialization",
           xlabel="1 / initial weight std. ε", ylabel="Updates")
    ax.legend(title="Dots: runs; dashed: per-seed fits", fontsize=8)
    fig.savefig(output / "onset-scaling.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _context_plot(config: Config, seed: int, fit: dict, output: Path) -> list[dict]:
    folder = _run_folder(config, seed, config.fit_initialization)
    prompt, target = prompts(config.dimension, config.context_evaluation_maximum,
                             config.context_evaluation_prompts,
                             config.context_evaluation_seed_offset + seed)
    prompt, target = prompt.to(config.device), target.to(config.device)
    baseline = float(target.square().mean() / config.dimension)
    network = LinearAttention(config.dimension, 1, config.fit_initialization,
                              300000 + seed).to(config.device).eval()
    rows = []
    for step in config.context_steps:
        checkpoint = folder / f"step-{step:06d}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Context evaluation requires {checkpoint}")
        saved = torch.load(checkpoint, map_location=config.device, weights_only=False)
        network.load_state_dict(saved["model"])
        for n in config.context_lengths:
            measured = measure(network, context_prefix(prompt, n), target)
            rows.append({"step": step, "context": n,
                         "normalized_risk": measured["risk"] / baseline})
    fig, ax = plt.subplots(figsize=(6.3, 3.7), layout="constrained")
    steps = np.array(config.context_steps, dtype=float)
    alpha = gain(steps, fit["initial_factor"], fit["clock"],
                 config.dimension, config.train_context)
    for n in config.context_lengths:
        measured = [row["normalized_risk"] for row in rows if row["context"] == n]
        line, = ax.plot(steps, measured, label=f"n={n}")
        gamma_n = 1 + (config.dimension + 1) / n
        ax.plot(steps, 1 - 2*alpha + gamma_n*alpha**2,
                "--", color=line.get_color())
    ax.set(title=f"Independent context error · seed {seed}",
           xlabel="Training updates", ylabel="MSE / zero-predictor MSE")
    ax.legend(title="Solid: network; dashed: toy", fontsize=8)
    fig.savefig(output / "context-fit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rows


def main() -> None:
    config = Config.read()
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(config.cpu_cores)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    records = {}
    for seed in config.seeds:
        for epsilon in config.initializations:
            folder = _run_folder(config, seed, epsilon)
            if not (folder / "summary.json").exists():
                raise FileNotFoundError(f"Train first: {folder}")
            records[(seed, epsilon)] = json.loads((folder / "metrics.json").read_text())["rows"]
    fits = {str(seed): fit_gain(records[(seed, config.fit_initialization)], config)
            for seed in config.seeds}
    threshold = .5 / (1 + (config.dimension + 1) / config.train_context)
    onsets = {str(seed): {str(epsilon): half_gain_onset(records[(seed, epsilon)], threshold)
                          for epsilon in config.initializations}
              for seed in config.seeds}
    output = artifact_root() / "linear-head-handoff" / "fit"
    output.mkdir(parents=True, exist_ok=True)
    _baseline_plot(config, records, fits, output)
    _onset_plot(config, onsets, output)
    context = _context_plot(config, config.seeds[0], fits[str(config.seeds[0])], output)
    source_sha = hashlib.sha256((HERE / "fit.py").read_bytes()).hexdigest()
    result = {"source_sha256": source_sha, "fit": fits, "half_gain_onsets": onsets,
              "context_evaluation": context,
              "theory": {"gamma_N": 1+(config.dimension+1)/config.train_context,
                         "gain_plateau": 1/(1+(config.dimension+1)/config.train_context)}}
    (output / "fit.json").write_text(json.dumps(result, indent=2, sort_keys=True,
                                                 allow_nan=False) + "\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
