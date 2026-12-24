"""Sequential KAN built from KANLayers."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.models.blocks.kan_layer import KANLayer


class KANMLP(nn.Module):
    """Sequential KAN: a stack of KANLayers with no inter-layer activation.

    The univariate functions inside each KANLayer already provide non-linearity,
    so no extra activation is required between layers (Liu et al. 2024 §2.4).
    """

    def __init__(
        self,
        dims: list[int],
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        if len(dims) < 2:
            raise ValueError("KANMLP requires at least input and output dims")
        layers = []
        for i in range(len(dims) - 1):
            layers.append(
                KANLayer(
                    dims[i],
                    dims[i + 1],
                    grid_size=grid_size,
                    spline_order=spline_order,
                    grid_range=grid_range,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
