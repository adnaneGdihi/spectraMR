"""The law of a growth equation, ``du/dt = div(D(u) grad u) + R(u)``, as two Kolmogorov-Arnold
edge functions: ``R = rho u (1 - u) f(u)`` and ``D = D_tissue g(u)`` with ``f, g >= 0``.

Zero weights give ``f = g = 1``: the logistic law with constant D.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from spectramr.models.blocks.kan_layer import KANLayer
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = ["NODES", "KanGrowthLaw"]

#: Densities the two curves are tabulated at.
NODES = 65
#: Bounds of f and g, which bound the explicit step.
F_MAX, G_MAX = 8.0, 3.0


@register_model(
    name="kan_growth_law",
    training_mode="reconstruction",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=False,
)
class KanGrowthLaw(nn.Module, IGenerator):
    """``forward(x)`` gives ``(2, len(x))``: ``f`` and ``g`` at the densities ``x``."""

    #: One-dimensional curves, not an image model.
    synthetic_forward_probe_skip = frozenset({"forward"})

    def __init__(self) -> None:
        super().__init__()
        self.reaction = KANLayer(1, 1, grid_size=6, grid_range=(0.0, 1.0))
        self.diffusion = KANLayer(1, 1, grid_size=6, grid_range=(0.0, 1.0))
        for curve in self.curves():
            self.set_coefficients(curve, torch.zeros(10))

    def curves(self) -> tuple[KANLayer, KANLayer]:
        return self.reaction, self.diffusion

    @torch.no_grad()
    def set_coefficients(self, curve: KANLayer, values: torch.Tensor) -> None:
        """The base weight of ``curve`` and its nine spline weights."""
        curve.base_weight.copy_(values[:1].view(1, 1))
        curve.spline_weight.copy_(values[1:].view(1, 1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        soft = [
            nn.functional.softplus(curve(x.reshape(-1, 1)))[:, 0] / math.log(2)
            for curve in self.curves()
        ]
        return torch.stack([soft[0].clamp(max=F_MAX), soft[1].clamp(max=G_MAX)])

    def tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        weight = self.reaction.base_weight
        return tuple(self(torch.linspace(0, 1, NODES, device=weight.device)))

    def generate(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward(x)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (2, math.prod(input_shape))

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def name(self) -> str:
        return "kan_growth_law"
