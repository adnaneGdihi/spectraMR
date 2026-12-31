"""The smallest registered network with every property a seat asks of one."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.models.registry import register_model

NAME = "seat_probe_network"


@register_model(NAME, training_mode="supervised", input_domain="image")
class SeatProbeNetwork(nn.Module):
    """A pointwise convolution that starts at the identity, then one step of its solver."""

    solver_data_consistency_slot: ClassVar[bool] = True

    def __init__(
        self, in_channels: int = 2, out_channels: int = 2, data_consistency: Any = None
    ) -> None:
        super().__init__()
        self.mix = nn.Conv2d(in_channels, out_channels, 1)
        nn.init.dirac_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)  # ty: ignore[invalid-argument-type]
        self.data_consistency = data_consistency

    def forward(
        self,
        x: torch.Tensor,
        kspace_measured: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.mix(x)
        if self.data_consistency is None:
            return x
        image = torch.complex(x[:, 0], x[:, 1])
        image = self.data_consistency(kspace_measured, image, mask=mask, maps=sensitivity_maps)
        return torch.view_as_real(image).movedim(-1, 1)
