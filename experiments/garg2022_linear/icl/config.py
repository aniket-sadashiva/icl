from dataclasses import asdict, dataclass
import json
from pathlib import Path

SIZES = {"tiny": (64, 3, 2), "small": (128, 6, 4), "standard": (256, 12, 8)}
TASKS = ("linear", "sparse", "relu", "tree")


@dataclass(frozen=True)
class Config:
    task: str = "linear"
    dimension: int = 20
    size: str = "standard"
    steps: int = 500_000
    batch_size: int = 64
    learning_rate: float = 1e-4
    curriculum: bool = True
    curriculum_interval: int = 2000
    seed: int = 0
    sparsity: int = 3
    hidden: int = 100
    depth: int = 4
    precision: str = "fp32"
    log_every: int = 100
    save_every: int = 10_000
    pool_functions: int = 0
    pool_prompts: int = 0

    def __post_init__(self):
        if self.task not in TASKS or self.size not in SIZES:
            raise ValueError("Unknown task or model size")
        for name in ("dimension", "steps", "batch_size", "curriculum_interval", "hidden", "depth", "log_every", "save_every"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.learning_rate <= 0 or not 1 <= self.sparsity <= self.dimension:
            raise ValueError("Invalid learning rate or sparsity")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("precision must be fp32 or bf16")
        if min(self.pool_functions, self.pool_prompts) < 0:
            raise ValueError("Pool sizes must be nonnegative")
        if self.pool_functions and self.pool_prompts:
            raise ValueError("Choose one pool restriction at a time")
        if (self.pool_functions or self.pool_prompts) and self.task != "linear":
            raise ValueError("Finite pools are only defined for the linear ablation")
        if self.pool_prompts and self.curriculum:
            raise ValueError("Finite-prompt ablation must disable curriculum")

    @property
    def multiplier(self):
        return 5 if self.task in ("relu", "tree") else 2

    @property
    def points(self):
        return self.multiplier * self.dimension + 1

    def stage(self, step):
        if step < 0:
            raise ValueError("step must be nonnegative")
        if not self.curriculum:
            return self.dimension, self.points
        d = min(self.dimension, 5 + step // self.curriculum_interval)
        return d, self.multiplier * d + 1

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def write(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")
