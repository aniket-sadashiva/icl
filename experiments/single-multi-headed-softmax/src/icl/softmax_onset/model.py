"""Query-only forward of a one-layer, multihead softmax attention model.

Input [batch, N+1, d+1] contains N paired (x,y) tokens and one (x_query,0).
This is Garg-inspired, not the pinned 12-layer, interleaved-token GPT-2.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SoftmaxRegressor(nn.Module):
    """Eight independent 32-wide heads, width 256, no biases or LayerNorm."""
    def __init__(self, d: int, width: int, heads: int, sigma: float, seed: int):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.d, self.width, self.heads = d, width, heads
        self.read_in = nn.Linear(d + 1, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.read_out = nn.Linear(width, 1, bias=False)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                scale = sigma / math.sqrt(2) if name == "output.weight" else sigma
                parameter.copy_(scale * torch.randn(parameter.shape, generator=generator))

    def forward(self, prompt: torch.Tensor) -> torch.Tensor:
        """Return query predictions [batch]; query sees all N labels and itself."""
        batch, tokens, _ = prompt.shape
        h = self.read_in(prompt)
        q = self.query(h[:, -1]).reshape(batch, self.heads, 1, -1)
        k = self.key(h).reshape(batch, tokens, self.heads, -1).transpose(1, 2)
        v = self.value(h).reshape(batch, tokens, self.heads, -1).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.width // self.heads)
        mix = F.softmax(scores, dim=-1) @ v
        mix = mix.transpose(1, 2).reshape(batch, self.width)
        return self.read_out(h[:, -1] + self.output(mix)).squeeze(-1)
