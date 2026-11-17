"""One explicit PyTorch linear-attention layer with separate Q, K and V.

Each projection has independently learned head blocks. Scores use 1/sqrt(D),
context contributions are averaged, and full value vectors are summed over
heads. There is no softmax, merged learned QK parameter, output projection,
LayerNorm, MLP, or imposed scalar-gain constraint. D=d+1 includes the label.
"""
import math
import torch
from torch import nn


class LinearAttention(nn.Module):
    """Map prompts [batch, n+1, d+1] to final-query scalar predictions [batch]."""
    def __init__(self, dimension: int, heads: int, epsilon: float, seed: int):
        super().__init__()
        self.dimension = dimension
        self.heads = heads
        self.head_width = dimension + 1
        D = self.head_width
        self.query = nn.Linear(D, heads*D, bias=False)
        self.key = nn.Linear(D, heads*D, bias=False)
        self.value = nn.Linear(D, heads*D, bias=False)
        self.reset_parameters(epsilon, seed)

    @torch.no_grad()
    def reset_parameters(self, epsilon: float, seed: int) -> None:
        """Dense Gaussian initialization; paired head prefixes; no zero masks."""
        D = self.head_width
        for h in range(self.heads):
            generator = torch.Generator().manual_seed(seed + 1009*h)
            for projection in (self.query,self.key,self.value):
                projection.weight[h*D:(h+1)*D].copy_(
                    epsilon*torch.randn(D,D,generator=generator))

    def head_outputs(self, prompt: torch.Tensor) -> torch.Tensor:
        """Return [batch, heads, D] outputs using actual Q/K/V projections."""
        B, length, D = prompt.shape
        n = length - 1
        q = self.query(prompt[:,-1]).reshape(B,self.heads,1,D)
        k = self.key(prompt[:,:-1]).reshape(B,n,self.heads,D).transpose(1,2)
        v = self.value(prompt[:,:-1]).reshape(B,n,self.heads,D).transpose(1,2)
        scores = (q @ k.transpose(-2,-1)) / math.sqrt(D)
        return ((scores @ v) / n).squeeze(2)

    def forward(self, prompt: torch.Tensor) -> torch.Tensor:
        return self.head_outputs(prompt).sum(dim=1)[:,-1]


def build(config: dict) -> LinearAttention:
    """Construct the explicitly configured layer without modifying global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config['initialization_seed'])
        return LinearAttention(config['in_dim'],config['head_num'],config['init'],
                               config['initialization_seed'])
