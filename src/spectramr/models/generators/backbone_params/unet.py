"""Params of the U-Net backbones: ``complex_unet`` and ``unet``.

Almost everything ComplexUNet reads is the generator's own key (attention, the feature norm,
the radial-band tokens, the reference width): the generator binds those through the build
context, so a node declares only what no one else owns.
"""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["ComplexUNetParams", "UNetParams"]


class ComplexUNetParams(BackboneParams):
    padding_mode: str | None = None
    phase_safe_dim: int | None = None


class UNetParams(ComplexUNetParams):
    """``unet`` builds ComplexUNet when a complex conv is declared, so it takes its params."""
