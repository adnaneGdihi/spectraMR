"""Stem and tail modules of the token transformers, and the Nyquist crop/pad pair."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.initialization import mark_init_protected


class OverlapPatchEmbed(nn.Module):
    """Patch embedding whose circular kernel overlaps ``p // 2`` bins into each neighbour."""

    def __init__(self, in_ch: int, dim: int, patch: int) -> None:
        super().__init__()
        if patch < 2:
            raise ValueError(f"OverlapPatchEmbed needs patch >= 2 to overlap; got {patch}.")
        half = patch // 2
        self.conv = nn.Conv2d(
            in_ch, dim, patch + 2 * half, stride=patch, padding=half, padding_mode="circular"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CircularTail(nn.Module):
    """``x + conv(x)``, the conv circular 3x3, bias-free and zero-initialised: identity at init."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, padding_mode="circular", bias=False)
        nn.init.zeros_(self.conv.weight)
        mark_init_protected(self.conv, "zero residual tail")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)


def crop_nyquist(x: torch.Tensor) -> torch.Tensor:
    """``[..., H, W]`` -> ``[..., H-1, W-1]``: drop the unpaired Nyquist index 0."""
    return x[..., 1:, 1:]


def pad_nyquist(x: torch.Tensor) -> torch.Tensor:
    """``[..., H, W]`` -> ``[..., H+1, W+1]``: zeros at index 0, never a copy of the input."""
    return F.pad(x, (1, 0, 1, 0))
