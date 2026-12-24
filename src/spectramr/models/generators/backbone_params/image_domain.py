"""Params of the image-domain U-Net backbones: ``sense_combined_unet`` and ``reference_guided_unet``."""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["ReferenceGuidedUNetParams", "SenseCombinedParams"]


class SenseCombinedParams(BackboneParams):
    """The coil-agnostic seat takes no knob: its widths come from the bridge."""


class ReferenceGuidedUNetParams(BackboneParams):
    """``reference_channels`` is the generator's (it prepends the reference), not the node's."""

    depth: int | None = None
    num_heads: int | None = None
    max_timesteps: int | None = None
