"""Blocks of the generative variant generators."""

import torch
import torch.nn as nn


class _InvertibleBlock(nn.Module):
    """Additive coupling layer."""

    def __init__(self, ch: int):
        super().__init__()
        half = ch // 2
        self.net = nn.Sequential(
            nn.Conv2d(half, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, half, 3, padding=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        y1 = x1
        y2 = x2 + self.net(x1)
        return torch.cat([y1, y2], dim=1)
