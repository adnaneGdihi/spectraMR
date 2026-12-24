"""Learned position tables for the token backbones, and how they meet another grid.

A table is learned at one grid and may be asked for another (an arm that
validates at a different matrix size). In image space the field of view is fixed,
so a larger grid samples it more finely and the table is resampled. In k-space the
bin spacing is fixed and a larger grid reaches higher frequencies, so the table is
cropped about the centre bin ``n // 2`` that ``fft2c`` places DC on, and a grid
larger than the table raises; stretching it would give every frequency the code
of another.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.blocks.attention_domains import validate_feature_domain


def centre_fit(table: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """Centre-crop ``[1, D, *S]`` to ``[1, D, *size]`` keeping ``S // 2`` at ``size // 2``.

    Raises when ``size`` exceeds ``S`` on any axis: frequencies beyond the table
    have no learned code, and repeating the edge code gives many tokens one code.
    """
    spatial = tuple(table.shape[2:])
    size = tuple(int(n) for n in size)
    if len(size) != len(spatial):
        raise ValueError(f"centre_fit: {len(size)}-D size for a {len(spatial)}-D table.")
    if any(n > ref for ref, n in zip(spatial, size, strict=True)):
        raise ValueError(
            f"k-space position table: the token grid {size} exceeds the table's reference "
            f"grid {spatial} (model_kwargs.image_size, divided by model_kwargs.patch_size for "
            "patch tokens). Set model_kwargs.image_size to the field size the data delivers."
        )
    index = [slice(None), slice(None)]
    for ref, n in zip(spatial, size, strict=True):
        start = ref // 2 - n // 2
        index.append(slice(start, start + n))
    return table[tuple(index)]


class LearnedPositions(nn.Module):
    """Learned 2-D position table for patch tokens, refit to the grid in use."""

    weight_decay_category: ClassVar[str] = "position"

    def __init__(self, dim: int, reference_grid: int, feature_domain: str):
        super().__init__()
        self.reference_grid = int(reference_grid)
        self.feature_domain = validate_feature_domain(feature_domain)
        self.table = nn.Parameter(torch.zeros(1, dim, reference_grid, reference_grid))
        nn.init.trunc_normal_(self.table, std=0.02)

    def forward(self, grid: tuple[int, int]) -> torch.Tensor:
        """``[1, N, D]`` positions for a ``grid`` token layout."""
        table = self.table
        if tuple(grid) != (self.reference_grid, self.reference_grid):
            if self.feature_domain == "kspace":
                table = centre_fit(table, tuple(grid))
            else:
                table = F.interpolate(table, size=grid, mode="bilinear", align_corners=False)
        return table.flatten(2).transpose(1, 2)


class LinePositions(nn.Module):
    """Learned per-line position table over k-space lines, refit about the centre line."""

    weight_decay_category: ClassVar[str] = "position"

    def __init__(self, dim: int, n: int):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.trunc_normal_(self.table, std=0.02)

    def forward(self, n: int) -> torch.Tensor:
        if n == self.table.shape[1]:
            return self.table
        return centre_fit(self.table.transpose(1, 2), (n,)).transpose(1, 2)
