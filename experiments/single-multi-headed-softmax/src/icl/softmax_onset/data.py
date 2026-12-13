"""Fresh Gaussian regression prompts, paired across optimizers and rates."""
import torch


def prompts(batch: int, n: int, d: int, seed: int, device: str):
    """Return [batch,n+1,d+1] prompts, targets [batch], and task weights.

    A given (seed,n,d,batch) produces the same examples for every optimizer.
    The query label is zero in the prompt and separately retained as target.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn(batch, d, generator=generator, device=device)
    x = torch.randn(batch, n + 1, d, generator=generator, device=device)
    y = torch.einsum("bnd,bd->bn", x, w)
    z = torch.cat((x, y.unsqueeze(-1)), dim=-1)
    z[:, -1, -1] = 0
    return z, y[:, -1], w


@torch.no_grad()
def bayes_query(prompt: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Posterior-mean query label for a noiseless isotropic Gaussian task.

    With N<d it projects w onto the span of observed context inputs; with
    N>=d the task is identified almost surely. Used only for evaluation.
    """
    d = w.shape[-1]
    x = prompt[:, :-1, :d]
    xq = prompt[:, -1, :d]
    if x.shape[1] >= d:
        return (xq * w).sum(-1)
    q, _ = torch.linalg.qr(x.transpose(-1, -2), mode="reduced")
    return ((q.transpose(-1, -2) @ xq.unsqueeze(-1)) *
            (q.transpose(-1, -2) @ w.unsqueeze(-1))).sum((-2, -1))


@torch.no_grad()
def evaluate(network, prompt, target, oracle, chunk: int = 128) -> dict:
    """Measure normalized MSE and fraction of Bayes-achievable signal learned."""
    prediction = torch.cat([network(p) for p in prompt.split(chunk)])
    signal = oracle.square().mean()
    excess = (prediction - oracle).square().mean()
    baseline = target.square().mean()
    zeroed = prompt.clone()
    zeroed[:, :-1, -1] = 0
    no_label = torch.cat([network(p) for p in zeroed.split(chunk)])
    d = prompt.shape[-1] - 1
    return dict(normalized_mse=float((prediction - target).square().mean() / d),
                baseline_mse=float(baseline / d),
                bayes_mse=float((oracle - target).square().mean() / d),
                learned_fraction=float(1 - excess / signal),
                label_effect=float((prediction - no_label).square().mean() / d))
