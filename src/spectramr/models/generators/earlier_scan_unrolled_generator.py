"""Unrolled reconstruction of a new scan that also reads an earlier scan of the same patient.

Each step refines the estimate :math:`x`, adds a suggestion :math:`p` computed from the estimate and
the earlier image, and returns to the measured lines. The suggestion passes through
:math:`I-A^HA`, which removes what the new scan has measured, so the earlier scan fills gaps and
does not overrule new data. The idea follows the trust-guided network of arXiv:2606.04419 at a size
that trains on one 16 GB GPU.
"""

from __future__ import annotations

import torch
from torch import nn

from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.infrastructure.physics.forward_operator import (
    MultiCoilDataConsistency,
    MultiCoilForwardOperator,
    NullSpaceProjection,
)
from spectramr.models.blocks.trellis_utils import zero_module
from spectramr.models.generators.unrolled_reconstruction_generator import (
    RegularizationBlock,
    check_coils,
)
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = ["EarlierScanUnrolledGenerator"]


@register_model(
    name="earlier_scan_unrolled",
    training_mode="reconstruction",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="image",
    accepts_complex=False,
    expects_real_imag_interleaved=True,
    requires_paired_data=True,
)
class EarlierScanUnrolledGenerator(nn.Module, IGenerator):
    """MoDL-style cascade with a second branch that reads the earlier image."""

    takes_sense_combined_input = True
    #: The strategy must supply ``earlier_image`` (``training.ssdu.earlier_scan``).
    takes_earlier_scan = True

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        num_cascades: int = 6,
        features: int = 64,
        num_coils: int = 1,
        lambda_dc: float = 1.0,
    ) -> None:
        super().__init__()
        if in_channels != 2 or out_channels != 2:
            raise ValueError(
                "earlier_scan_unrolled works on one real/imag image: in_channels and out_channels "
                f"must be 2, got {in_channels} and {out_channels}."
            )
        self.num_coils = int(num_coils)
        self.operator = MultiCoilForwardOperator()
        self.unmeasured = NullSpaceProjection(self.operator)

        def blocks(channels: int) -> nn.ModuleList:
            stack = nn.ModuleList(
                RegularizationBlock(channels, 2, features) for _ in range(num_cascades)
            )
            for block in stack:  # the cascade starts at plain data-consistency steps
                zero_module(block.model[-1])  # ty: ignore[not-subscriptable, invalid-argument-type]
            return stack

        self.refine = blocks(2)
        self.suggest = blocks(4)
        self.dc_layers = nn.ModuleList(
            MultiCoilDataConsistency(self.operator, lambda_dc=lambda_dc, learnable=True)
            for _ in range(num_cascades)
        )

    def forward(
        self,
        x: torch.Tensor,
        kspace_measured: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
        earlier_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` and ``earlier_image`` are ``[B, 2, H, W]``; an empty earlier image is zero."""
        if (kspace_measured is None) != (mask is None):
            raise ValueError("data consistency needs both kspace_measured and mask.")
        measured = kspace_measured is not None
        if measured:
            if earlier_image is None:
                raise ValueError(f"{self.name} needs earlier_image (training.ssdu.earlier_scan).")
            check_coils(self.num_coils, kspace_measured, sensitivity_maps, self.name)
            self.operator.set_coil_sensitivities(sensitivity_maps)  # ty: ignore[invalid-argument-type]
            self.operator.set_mask(mask)  # ty: ignore[invalid-argument-type]
        earlier = torch.zeros_like(x) if earlier_image is None else earlier_image.to(x.dtype)
        for refine, suggest, dc in zip(self.refine, self.suggest, self.dc_layers, strict=True):
            x = x + refine(x)
            suggestion = suggest(torch.cat([x, earlier], dim=1))
            if not measured:
                x = x + suggestion
                continue
            gap = self.unmeasured(as_complex_coils(suggestion.float(), name="suggestion"))
            x = dc(x + as_interleaved(gap).to(x.dtype), kspace_measured)
        return x

    @property
    def name(self) -> str:
        return "earlier_scan_unrolled"
