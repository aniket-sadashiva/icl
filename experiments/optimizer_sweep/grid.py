"""The sweep: optimizer hyperparameter grids, conditions, chunks and eval schedule.

Every run is one (optimizer, hyperparameters, epsilon, seed). Runs sharing a
seed see identical training prompts, batch order and evaluation prompts, and
runs sharing (seed, epsilon) also share the initial weights, so every
comparison within a seed is paired.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import itertools

import numpy as np

OPTIMIZERS = ("sgd", "adam", "adamw", "muon")
# Every hyperparameter any optimizer uses; absent ones are NaN in run tables.
HYPERPARAMETERS = ("lr", "momentum", "nesterov", "beta1", "beta2", "eps", "weight_decay")

ADAM_LRS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
FULL_GRID = {
    "sgd": {"lr": (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
            "momentum": (0.0, 0.9, 0.99),
            "weight_decay": (0.0, 1e-4, 1e-3, 1e-2)},
    # Garg et al.'s Adam: torch Adam, no weight decay, no clipping, no schedule.
    "adam": {"lr": ADAM_LRS,
             "beta1": (0.0, 0.5, 0.9, 0.95),
             "beta2": (0.9, 0.99, 0.999, 0.9999),
             "eps": (1e-12, 1e-8, 1e-6, 1e-4)},
    # Decoupled weight decay; weight_decay=0 would duplicate Adam exactly.
    "adamw": {"lr": ADAM_LRS,
              "beta1": (0.0, 0.5, 0.9, 0.95),
              "beta2": (0.9, 0.99, 0.999, 0.9999),
              "eps": (1e-12, 1e-8, 1e-6, 1e-4),
              "weight_decay": (1e-4, 1e-3, 1e-2, 1e-1)},
    "muon": {"lr": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1),
             "momentum": (0.0, 0.9, 0.95, 0.99),
             "nesterov": (False, True),
             "weight_decay": (0.0, 1e-4, 1e-3, 1e-2, 1e-1)},
}


def combinations(grid: dict) -> list[dict]:
    """Expand one optimizer's grid in a fixed order, removing exact duplicates.

    Muon with momentum 0 is identical with or without Nesterov, so only
    nesterov=False is kept for it.
    """
    names = list(grid)
    out = []
    for values in itertools.product(*(grid[name] for name in names)):
        combo = dict(zip(names, values))
        if combo.get("nesterov") and combo.get("momentum") == 0:
            continue
        out.append(combo)
    return out


@dataclass(frozen=True)
class Settings:
    """Everything that affects results. Defaults are the full sweep."""

    dimension: int = 4
    train_context: int = 31
    train_prompts: int = 5000
    batch_size: int = 256
    updates: int = 50_000
    eval_points: int = 400
    validation_prompts: int = 1024
    test_prompts: int = 1024
    train_eval_prompts: int = 1024
    context_lengths: tuple = (4, 8, 31)
    context_prompts: int = 2048
    context_maximum: int = 124
    seeds: tuple = (10, 11, 12)
    epsilons: tuple = (0.01, 0.02, 0.04, 0.08, 0.1)
    combos_per_chunk: int = 448
    divergence_loss: float = 1e8
    grid: dict = field(default_factory=lambda: FULL_GRID)

    def to_json(self) -> dict:
        data = asdict(self)
        data["grid"] = {name: {k: list(v) for k, v in grid.items()} for name, grid in self.grid.items()}
        data["context_lengths"] = list(self.context_lengths)
        data["seeds"] = list(self.seeds)
        data["epsilons"] = list(self.epsilons)
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Settings":
        data = dict(data)
        data["grid"] = {name: {k: tuple(v) for k, v in grid.items()} for name, grid in data["grid"].items()}
        for name in ("context_lengths", "seeds", "epsilons"):
            data[name] = tuple(data[name])
        return cls(**data)


def smoke_settings() -> Settings:
    """A tiny sweep exercising every optimizer, for tests and Colab smoke runs."""
    return Settings(
        train_prompts=256, batch_size=32, updates=300, eval_points=40,
        validation_prompts=128, test_prompts=128, train_eval_prompts=128,
        context_prompts=128, seeds=(10,), epsilons=(0.01, 0.1), combos_per_chunk=4,
        grid={"sgd": {"lr": (0.03, 1.0), "momentum": (0.0, 0.9), "weight_decay": (0.0,)},
              "adam": {"lr": (1e-3, 1e-1), "beta1": (0.9,), "beta2": (0.999,), "eps": (1e-8,)},
              "adamw": {"lr": (1e-2,), "beta1": (0.9,), "beta2": (0.999,), "eps": (1e-8,),
                        "weight_decay": (1e-2,)},
              "muon": {"lr": (1e-2,), "momentum": (0.0, 0.95), "nesterov": (False, True),
                       "weight_decay": (0.0,)}},
    )


PRESETS = {"full": Settings, "smoke": smoke_settings}


@dataclass(frozen=True)
class Chunk:
    """A block of hyperparameter combinations x all epsilons, for one seed."""

    optimizer: str
    seed: int
    block: int
    blocks: int
    combos: tuple  # tuple of dicts, in grid order

    @property
    def name(self) -> str:
        return f"{self.optimizer}-seed{self.seed}-block{self.block + 1:02d}of{self.blocks:02d}"

    def runs(self, settings: Settings) -> list[dict]:
        """One row per run: hyperparameters (NaN where unused), epsilon, seed."""
        rows = []
        for index, combo in enumerate(self.combos):
            for epsilon in settings.epsilons:
                row = {name: float("nan") for name in HYPERPARAMETERS}
                row.update({k: float(v) for k, v in combo.items()})
                row.update(optimizer=self.optimizer, epsilon=float(epsilon), seed=self.seed,
                           combo_index=self.block * settings.combos_per_chunk + index)
                rows.append(row)
        return rows


def chunks(settings: Settings) -> list[Chunk]:
    """Seed-major order, so each seed's paired runs finish close together in time."""
    out = []
    for seed in settings.seeds:
        for optimizer in OPTIMIZERS:
            if optimizer not in settings.grid:
                continue
            combos = combinations(settings.grid[optimizer])
            size = settings.combos_per_chunk
            blocks = -(-len(combos) // size)
            for block in range(blocks):
                out.append(Chunk(optimizer, seed, block, blocks,
                                 tuple(combos[block * size:(block + 1) * size])))
    return out


def eval_steps(updates: int, points: int) -> np.ndarray:
    """Step 0, then log-spaced steps through `updates` (every step at first)."""
    steps = np.unique(np.round(np.geomspace(1, updates, points)).astype(np.int64))
    return np.concatenate(([0], steps))
