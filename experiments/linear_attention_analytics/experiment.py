"""Portable one-head Gaussian regression training used for the analytic fit.

Run this folder in its destination repository. The source study in ICL uses a
shared launcher and CUDA graphs; this small version uses ordinary PyTorch SGD.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import torch

from model import LinearAttention

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    """One study; prompts have shape [batch, context + 1, dimension + 1]."""

    dimension: int
    train_context: int
    heads: int
    initializations: tuple[float, ...]
    seeds: tuple[int, ...]
    train_prompts: int
    validation_prompts: int
    batch_size: int
    updates: int
    learning_rate: float
    evaluate_every: int
    checkpoint_every: int
    fit_initialization: float
    fit_through_update: int
    context_evaluation_prompts: int
    context_evaluation_seed_offset: int
    context_evaluation_maximum: int
    context_lengths: tuple[int, ...]
    context_steps: tuple[int, ...]
    device: str
    cpu_cores: int

    @classmethod
    def read(cls, path: Path = HERE / "config.json") -> Config:
        raw = json.loads(path.read_text())
        for name in ("initializations", "seeds", "context_lengths", "context_steps"):
            raw[name] = tuple(raw[name])
        config = cls(**raw)
        if config.dimension < 1 or config.train_context < 1 or config.heads != 1:
            raise ValueError("This handoff fits one head with positive dimension/context")
        if config.cpu_cores < 1 or config.cpu_cores > 32:
            raise ValueError("cpu_cores must be in 1..32")
        if config.batch_size < 1 or config.updates < 1 or config.learning_rate <= 0:
            raise ValueError("Require positive batch size, updates and learning rate")
        if config.evaluate_every < 1 or config.checkpoint_every < 1:
            raise ValueError("Evaluation and checkpoint intervals must be positive")
        if not 0 < config.fit_through_update <= config.updates:
            raise ValueError("fit_through_update must fall inside the training budget")
        if config.fit_initialization not in config.initializations:
            raise ValueError("fit_initialization needs a trained run")
        if not config.seeds or any(epsilon <= 0 for epsilon in config.initializations):
            raise ValueError("Require seeds and positive initialization scales")
        if max(config.context_lengths) > config.context_evaluation_maximum:
            raise ValueError("context evaluation must contain every requested length")
        if any(step < 0 or step > config.fit_through_update or
               (step % config.checkpoint_every != 0 and step != config.updates)
               for step in config.context_steps):
            raise ValueError("Each context step needs a retained checkpoint")
        return config


def prompts(dimension: int, context: int, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw x,w independently N(0,I); return masked prompts and query labels.

    One prompt has `context` labeled tokens [x_i,y_i] and one query [x_q,0].
    This reproduces the source study's draw order, including the fixed task w.
    """
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(count, context + 1, dimension, generator=generator)
    w = torch.randn(count, dimension, 1, generator=generator)
    y = (x @ w).squeeze(-1)
    prompt = torch.cat((x, y.unsqueeze(-1)), dim=-1)
    prompt[:, -1, -1] = 0
    return prompt, y[:, -1]


def context_prefix(prompt: torch.Tensor, length: int) -> torch.Tensor:
    """Keep the first `length` labels and the original final query token."""
    return torch.cat((prompt[:, :length], prompt[:, -1:]), dim=1)


@torch.no_grad()
def measure(network: LinearAttention, prompt: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """MSE/d and least-squares gain on h_n = beta_n^T x_q."""
    prediction = torch.cat([network(chunk) for chunk in prompt.split(256)])
    d = prompt.shape[-1] - 1
    beta = (prompt[:, :-1, :d] * prompt[:, :-1, d:]).mean(dim=1)
    h = (beta * prompt[:, -1, :d]).sum(dim=1)
    return {
        "risk": float((prediction - target).square().mean() / d),
        "alpha": float((prediction * h).mean() / h.square().mean()),
        "zero_predictor_risk": float(target.square().mean() / d),
    }


def _json(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _checkpoint(path: Path, state: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _source_identity() -> dict[str, str]:
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
            for name in ("model.py", "experiment.py")}


def run_spec(config: Config, seed: int, epsilon: float) -> dict:
    """Resolve every update-affecting setting before choosing an artifact path."""
    return {
        "schema": 1,
        "dimension": config.dimension,
        "context": config.train_context,
        "heads": config.heads,
        "epsilon": epsilon,
        "seed": seed,
        "train_prompts": config.train_prompts,
        "validation_prompts": config.validation_prompts,
        "batch_size": config.batch_size,
        "updates": config.updates,
        "learning_rate": config.learning_rate,
        "evaluate_every": config.evaluate_every,
        "checkpoint_every": config.checkpoint_every,
        "checkpoint_until": config.fit_through_update,
        "device": config.device,
        "cpu_cores": config.cpu_cores,
        "optimizer": "SGD, no momentum or weight decay",
        "objective": "half MSE",
        "torch_version": torch.__version__,
        "source_sha256": _source_identity(),
    }


def run_id(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def artifact_root() -> Path:
    return Path(os.environ.get("ICL_ARTIFACT_ROOT", HERE / "results")).expanduser().resolve()


def train_one(config: Config, seed: int, epsilon: float) -> Path:
    """Train or resume one frozen seed/epsilon run; skip completed identities."""
    spec = run_spec(config, seed, epsilon)
    folder = artifact_root() / "linear-head-handoff" / "runs" / run_id(spec)
    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / "summary.json"
    if summary.exists():
        if json.loads((folder / "spec.json").read_text()) != spec:
            raise RuntimeError("Completed run's source or settings changed")
        return folder
    if config.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA training")
    torch.set_num_threads(config.cpu_cores)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    _json(folder / "spec.json", spec)
    network = LinearAttention(config.dimension, 1, epsilon, 300000 + seed).to(config.device)
    optimizer = torch.optim.SGD(network.parameters(), lr=config.learning_rate,
                                momentum=0, weight_decay=0, foreach=False)
    train_x, train_y = prompts(config.dimension, config.train_context, config.train_prompts, seed)
    validation_x, validation_y = prompts(config.dimension, config.train_context,
                                         config.validation_prompts, 100000 + seed)
    order = torch.randint(config.train_prompts, (config.updates, config.batch_size),
                          generator=torch.Generator().manual_seed(800000 + seed))
    train_x, train_y = train_x.to(config.device), train_y.to(config.device)
    validation_x, validation_y = validation_x.to(config.device), validation_y.to(config.device)
    order = order.to(config.device)
    latest = folder / "latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location=config.device, weights_only=False)
        if saved["spec"] != spec:
            raise RuntimeError("Cannot resume with changed source or settings")
        network.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        records = saved["metrics"]
    else:
        start = 0
        records = [dict(step=0, **measure(network, validation_x, validation_y))]
        state = dict(spec=spec, step=0, model=network.state_dict(),
                     optimizer=optimizer.state_dict(), metrics=records)
        _checkpoint(latest, state)
        _checkpoint(folder / "step-000000.pt", state)
    for step in range(start + 1, config.updates + 1):
        indices = order[step - 1]
        optimizer.zero_grad(set_to_none=True)
        loss = .5 * (network(train_x[indices]) - train_y[indices]).square().mean()
        loss.backward()
        optimizer.step()
        if step % config.evaluate_every == 0 or step == config.updates:
            records.append(dict(step=step, **measure(network, validation_x, validation_y)))
        if step % config.checkpoint_every == 0 or step == config.updates:
            state = dict(spec=spec, step=step, model=network.state_dict(),
                         optimizer=optimizer.state_dict(), metrics=records)
            _checkpoint(latest, state)
            if step <= config.fit_through_update or step == config.updates:
                _checkpoint(folder / f"step-{step:06d}.pt", state)
            print(f"seed={seed} epsilon={epsilon:g} step={step}/{config.updates}", flush=True)
    _json(folder / "metrics.json", {"spec": spec, "rows": records})
    _json(summary, {"run_id": run_id(spec), "step": config.updates,
                    "processed_prompts": config.updates * config.batch_size,
                    "final": records[-1]})
    return folder


def main() -> None:
    config = Config.read()
    for seed in config.seeds:
        for epsilon in config.initializations:
            train_one(config, seed, epsilon)


if __name__ == "__main__":
    main()
