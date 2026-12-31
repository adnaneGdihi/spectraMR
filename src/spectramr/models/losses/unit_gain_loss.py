r"""Penalise a reconstruction that passes on less, or more, of a real change than went in.

For the blobs of ``core.metrics.change_probe`` with signals :math:`s_i`, the response of :math:`f`
at its input :math:`y` is the finite difference along the injected change,

.. math::  g_i=\frac{\langle s_i,\,f(y+\delta\sum_j s_j)-f(y)\rangle}{\delta\lVert s_i\rVert^2},
           \qquad \mathcal L=\operatorname{mean}_i (g_i-1)^2 .

The pattern comes from ``target``, so its noise must be independent of the input's: use it on a
repetition-pair target. The grid moves by a random offset each step, so no position is favoured.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from spectramr.core.metrics.change_probe import ChangeProbeSpec, build_probe
from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.models.losses.registry import register_loss

__all__ = ["UnitGainLoss"]


@register_loss(name="unit_gain", domain="kspace")
class UnitGainLoss(nn.Module):
    """``mean (g - 1)^2`` over the active blobs; costs one more generator forward.

    ``change_forward`` maps a complex coil k-space change to the network's output on the changed
    input. The reconstruction step supplies it; without it the loss raises.
    """

    def __init__(
        self,
        relative_change: float = ChangeProbeSpec.relative_change,
        blob_sigma_px: float = ChangeProbeSpec.blob_sigma_px,
        spacing_px: int = ChangeProbeSpec.spacing_px,
        foreground: float = ChangeProbeSpec.foreground,
    ) -> None:
        super().__init__()
        self.spec = ChangeProbeSpec(relative_change, blob_sigma_px, spacing_px, foreground)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        change_forward: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if change_forward is None:
            raise ValueError(
                "unit_gain needs change_forward, which only the shared reconstruction step "
                "supplies; use a strategy that trains through it."
            )
        shift = torch.rand(2, device=pred.device) * self.spec.spacing_px
        with torch.no_grad():
            probe = build_probe(
                as_complex_coils(target, name="target"),
                self.spec,
                shift=shift - self.spec.spacing_px / 2,
            )
            energy = probe.image_energy()
        moved = change_forward(self.spec.relative_change * probe.signal)
        response = as_complex_coils(moved, name="changed output") - as_complex_coils(
            pred, name="prediction"
        )
        gain = probe.read(response * probe.bins, energy) / self.spec.relative_change
        missing = (gain - 1.0) * probe.active
        return missing.square().sum() / probe.active.sum().clamp(min=1.0)
