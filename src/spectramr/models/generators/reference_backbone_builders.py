"""Registered builder for ``reference_guided_unet``, which fuses a source-contrast reference."""

from __future__ import annotations

import torch.nn as nn

from spectramr.models.generators.backbone_builders import BackboneBuildContext, register_backbone
from spectramr.models.generators.backbone_params import ReferenceGuidedUNetParams


@register_backbone("reference_guided_unet", params=ReferenceGuidedUNetParams)
def _build_reference_guided_unet(
    ctx: BackboneBuildContext, params: ReferenceGuidedUNetParams
) -> nn.Module:
    from spectramr.models.generators.reference_guided_unet import ReferenceGuidedUNet

    # Source and target align pixel for pixel in image space only; fusing their
    # k-space bins would pair frequencies, not anatomy.
    if ctx.feature_domain != "image":
        raise ValueError(
            "backbone_type 'reference_guided_unet' fuses the reference in image space; "
            "set model.model_kwargs.force_pure_kspace: false."
        )
    if ctx.reference_channels <= 0:
        raise ValueError(
            "backbone_type 'reference_guided_unet' needs model.model_kwargs.reference_channels "
            "and data.pairing.source_layout: separate."
        )
    return ReferenceGuidedUNet(
        in_channels=ctx.in_channels,
        out_channels=ctx.out_channels,
        reference_channels=ctx.reference_channels,
        width=ctx.width,
        levels=3 if params.depth is None else params.depth,
        heads=ctx.derived_heads if params.num_heads is None else params.num_heads,
        max_timesteps=params.max_timesteps,
        contrast_emb_dim=ctx.contrast_emb_dim,
    )
