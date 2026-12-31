"""A pre-norm transformer that can keep the keys and values of what it has read."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["CachedDecoder"]

#: Keys and values ``[B, heads, L, d/heads]`` of one layer.
Cache = list[tuple[torch.Tensor, torch.Tensor]]


class _Layer(nn.Module):
    def __init__(self, width: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads = heads
        self.norm_1, self.norm_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        past: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm_1(x))
            .view(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        read = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(read.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm_2(x)), (k, v)


class CachedDecoder(nn.Module):
    """``forward(x, mask, cache)`` returns the output of ``x`` and the cache with ``x`` added.

    ``mask`` is True where a token of ``x`` (rows) may read a token of cache + ``x`` (columns);
    ``None``: everywhere. A caller that only asks a question drops the returned cache.
    """

    def __init__(self, width: int, depth: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"width {width} is not a multiple of heads {heads}")
        self.layers = nn.ModuleList(_Layer(width, heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, cache: Cache | None = None
    ) -> tuple[torch.Tensor, Cache]:
        grown: Cache = []
        for i, layer in enumerate(self.layers):
            x, held = layer(x, mask, None if cache is None else cache[i])
            grown.append(held)
        return self.norm(x), grown
