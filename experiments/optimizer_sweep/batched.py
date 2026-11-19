"""Many independent one-head linear-attention models trained at once.

Parameters for R runs are one tensor P of shape [R, 3, D, D] holding the Q, K
and V weights of Nandan's `LinearAttention` (nn.Linear convention, y = W z),
with D = d + 1. That model's query prediction is

    pred = (1/sqrt(D)) * mean_i (Q z_q . K z_i) * (V z_i)[-1]
         = z_q^T Q^T K S u / sqrt(D),   S = mean_i z_i z_i^T,  u = V[-1, :]

so a prompt enters only through (z_q, S). Writing A = Q^T K,

    pred = sum_{ijk} A_ij u_k (z_q)_i S_jk / sqrt(D) = <A (x) u, z_q (x) S> / sqrt(D)

i.e. one matrix product between a D^3-vector per run and a D^3-vector per
prompt. The prompt features are computed once and shared by all runs, which is
what makes batching thousands of runs cheap. The equivalence with
`model.LinearAttention` is checked in the tests.

Optimizers follow torch 2.7's single-tensor SGD/Adam/AdamW update equations
exactly, with per-run hyperparameters. Muon follows torch 2.9's
`torch.optim.Muon` (momentum via lerp, optional Nesterov, 5 Newton-Schulz
steps, decoupled weight decay, square matrices so no shape scaling), except
that Newton-Schulz runs in the parameter dtype rather than bfloat16.
"""

from __future__ import annotations

import math

import torch

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
NS_EPS = 1e-7


class PromptSet:
    """Precomputed (z_q, S, y, h) for a fixed set of prompts on one device.

    h = (mean_i y_i x_i)^T x_q is the one-step-GD read-out used for the gain.
    """

    def __init__(self, prompt: torch.Tensor, target: torch.Tensor, device, dtype=torch.float32):
        prompt = prompt.to(device=device, dtype=dtype)
        d = prompt.shape[-1] - 1
        context = prompt[:, :-1]
        query = prompt[:, -1]
        second_moment = torch.einsum("bni,bnj->bij", context, context) / context.shape[1]
        self.features = torch.einsum("bi,bjk->bijk", query, second_moment).reshape(len(prompt), -1)
        self.target = target.to(device=device, dtype=dtype)
        beta = (context[:, :, :d] * context[:, :, d:]).mean(dim=1)
        self.readout = (beta * query[:, :d]).sum(dim=1)
        self.dimension = d

    def __len__(self) -> int:
        return self.target.shape[0]

    def subset(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[indices], self.target[indices]


def predict(params: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """params [R,3,D,D], prompt features [B,D^3] -> predictions [R,B]."""
    q, k, v = params.unbind(dim=1)
    qk = q.transpose(1, 2) @ k                                  # [R,D,D] = Q^T K
    weights = torch.einsum("rij,rk->rijk", qk, v[:, -1, :])    # [R,D,D,D]
    return weights.reshape(params.shape[0], -1) @ features.T / math.sqrt(params.shape[-1])


@torch.no_grad()
def measure(params: torch.Tensor, prompts: PromptSet, chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-run risk (MSE/d) and gain alpha, matching Nandan's `measure`."""
    risk = torch.zeros(params.shape[0], dtype=params.dtype, device=params.device)
    cross = torch.zeros_like(risk)
    for start in range(0, len(prompts), chunk):
        sl = slice(start, start + chunk)
        pred = predict(params, prompts.features[sl])
        risk += (pred - prompts.target[sl]).square().sum(dim=1)
        cross += (pred * prompts.readout[sl]).sum(dim=1)
    n = len(prompts)
    return risk / n / prompts.dimension, (cross / n) / prompts.readout.square().mean()


def _column(values, like: torch.Tensor) -> torch.Tensor:
    """Per-run hyperparameter vector shaped to broadcast against [R,3,D,D]."""
    return torch.as_tensor(values, dtype=like.dtype, device=like.device).reshape(-1, 1, 1, 1)


class BatchedOptimizer:
    """Per-run hyperparameters; state tensors match the parameter shape."""

    state_names: tuple = ()

    def __init__(self, params: torch.Tensor, runs: list[dict]):
        self.step_count = 0
        self.state = {name: torch.zeros_like(params) for name in self.state_names}
        self.lr = _column([r["lr"] for r in runs], params)

    def step(self, params: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {"step_count": self.step_count, **{k: v.clone() for k, v in self.state.items()}}

    def load_state_dict(self, data: dict) -> None:
        self.step_count = data["step_count"]
        for name in self.state_names:
            self.state[name].copy_(data[name])


class SGD(BatchedOptimizer):
    """torch.optim.SGD with dampening 0, nesterov False."""

    state_names = ("momentum_buffer",)

    def __init__(self, params, runs):
        super().__init__(params, runs)
        self.momentum = _column([r["momentum"] for r in runs], params)
        self.weight_decay = _column([r["weight_decay"] for r in runs], params)

    def step(self, params, grad):
        self.step_count += 1
        grad = grad + self.weight_decay * params
        # torch initializes the buffer to the first gradient; with a zero
        # buffer, momentum*0 + grad is the same thing.
        buffer = self.momentum * self.state["momentum_buffer"] + grad
        self.state["momentum_buffer"] = buffer
        return params - self.lr * buffer


class Adam(BatchedOptimizer):
    """torch.optim.Adam (decoupled=False, wd=0) and AdamW (decoupled weight decay)."""

    state_names = ("exp_avg", "exp_avg_sq")

    def __init__(self, params, runs, decoupled: bool):
        super().__init__(params, runs)
        beta1 = [r["beta1"] for r in runs]
        beta2 = [r["beta2"] for r in runs]
        self.beta1_t = _column(beta1, params)
        self.beta2_t = _column(beta2, params)
        self.eps = _column([r["eps"] for r in runs], params)
        # torch computes bias corrections as Python floats, i.e. in float64.
        as64 = dict(dtype=torch.float64, device=params.device)
        self.lr64 = torch.tensor([r["lr"] for r in runs], **as64).reshape(-1, 1, 1, 1)
        self.beta1_64 = torch.tensor(beta1, **as64).reshape(-1, 1, 1, 1)
        self.beta2_64 = torch.tensor(beta2, **as64).reshape(-1, 1, 1, 1)
        wd = [0.0 if math.isnan(r["weight_decay"]) else r["weight_decay"] for r in runs]
        if not decoupled and any(wd):
            raise ValueError("Garg-style Adam has no weight decay")
        self.decay = _column([1 - r["lr"] * w for r, w in zip(runs, wd)], params)

    def step(self, params, grad):
        self.step_count += 1
        t = self.step_count
        params = params * self.decay
        exp_avg = torch.lerp(self.state["exp_avg"], grad, 1 - self.beta1_t)
        exp_avg_sq = self.beta2_t * self.state["exp_avg_sq"] + (1 - self.beta2_t) * grad * grad
        self.state["exp_avg"], self.state["exp_avg_sq"] = exp_avg, exp_avg_sq
        step_size = (self.lr64 / (1 - self.beta1_64 ** t)).to(params.dtype)
        correction2_sqrt = ((1 - self.beta2_64 ** t) ** 0.5).to(params.dtype)
        denom = exp_avg_sq.sqrt() / correction2_sqrt + self.eps
        return params - step_size * exp_avg / denom


def orthogonalize(matrix: torch.Tensor, steps: int = NS_STEPS) -> torch.Tensor:
    """Batched quintic Newton-Schulz iteration on square matrices [..., D, D]."""
    a, b, c = NS_COEFFICIENTS
    norm = torch.linalg.matrix_norm(matrix, keepdim=True).clamp(min=NS_EPS)
    x = matrix / norm
    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x


class Muon(BatchedOptimizer):
    """torch.optim.Muon on each of Q, K, V separately (all square)."""

    state_names = ("momentum_buffer",)

    def __init__(self, params, runs):
        super().__init__(params, runs)
        self.momentum = _column([r["momentum"] for r in runs], params)
        self.nesterov = _column([r["nesterov"] for r in runs], params)
        self.decay = _column([1 - r["lr"] * r["weight_decay"] for r in runs], params)

    def step(self, params, grad):
        self.step_count += 1
        buffer = torch.lerp(self.state["momentum_buffer"], grad, 1 - self.momentum)
        self.state["momentum_buffer"] = buffer
        direction = torch.where(self.nesterov > 0, torch.lerp(grad, buffer, self.momentum), buffer)
        update = orthogonalize(direction)
        return params * self.decay - self.lr * update


def make_optimizer(name: str, params: torch.Tensor, runs: list[dict]) -> BatchedOptimizer:
    if name == "sgd":
        return SGD(params, runs)
    if name == "adam":
        return Adam(params, runs, decoupled=False)
    if name == "adamw":
        return Adam(params, runs, decoupled=True)
    if name == "muon":
        return Muon(params, runs)
    raise ValueError(f"Unknown optimizer {name}")
