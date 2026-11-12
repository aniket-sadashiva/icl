"""GPT-2 style pre-normalized decoder, written independently in PyTorch."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import SIZES


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-5)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)

    def forward(self, x):
        b, t, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        x = x + self.attention_out(a.transpose(1, 2).reshape(b, t, width))
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate="tanh"))


class InContextTransformer(nn.Module):
    def __init__(self, dimension, max_points, size="standard"):
        super().__init__()
        width, layers, heads = SIZES[size]
        self.dimension = dimension
        self.max_points = max_points
        self.read_in = nn.Linear(dimension, width)
        self.positions = nn.Embedding(2 * max_points, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width, eps=1e-5)
        self.read_out = nn.Linear(width, 1)
        # Paper does not state initialization; use documented GPT-2 conventions.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        for block in self.blocks:
            for projection in (block.attention_out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, xs, ys):
        if xs.ndim != 3 or ys.shape != xs.shape[:2] or xs.shape[-1] != self.dimension:
            raise ValueError("Expected xs [batch, points, dimension] and ys [batch, points]")
        b, n, d = xs.shape
        if not 1 <= n <= self.max_points:
            raise ValueError("Prompt length exceeds configured positional embeddings")
        # x_i predicts y_i; y_i occurs strictly after its own prediction.
        labels = torch.cat((ys.unsqueeze(-1), torch.zeros_like(xs[..., 1:])), dim=-1)
        tokens = torch.stack((xs, labels), dim=2).reshape(b, 2 * n, d)
        h = self.read_in(tokens) + self.positions(torch.arange(2 * n, device=xs.device))
        for block in self.blocks:
            h = block(h)
        return self.read_out(self.norm(h))[:, ::2, 0]
