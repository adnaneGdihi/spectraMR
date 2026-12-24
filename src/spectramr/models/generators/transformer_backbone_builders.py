"""Registered builders for the transformer backbones that take a ``backbone`` node."""

from __future__ import annotations

import torch.nn as nn

from spectramr.models.generators.backbone_builders import (
    BackboneBuildContext,
    log_scaled_stem_channels,
    register_backbone,
)
from spectramr.models.generators.backbone_params import (
    KSpaceFormerParams,
    LineTransformerParams,
    PatchTransformerParams,
)
from spectramr.models.generators.token_geometry import (
    token_geometry_from_params,
    token_positions_from_params,
)


def _or(value, default):
    return default if value is None else value


def _patch_backbone(cls: type, ctx: BackboneBuildContext, p: PatchTransformerParams, depth: int):
    return cls(
        in_channels=ctx.in_channels,
        out_channels=ctx.out_channels,
        image_size=ctx.side,
        dim=ctx.width,
        depth=_or(p.num_layers, depth),
        heads=_or(p.num_heads, ctx.derived_heads),
        patch_size=_or(p.patch_size, 8),
        mlp_ratio=_or(p.mlp_ratio, 4.0),
        feature_domain=ctx.feature_domain,
        max_timesteps=p.max_timesteps,
        contrast_emb_dim=ctx.contrast_emb_dim,
        log_scaled_channels=log_scaled_stem_channels(ctx),
        geometry_channels=ctx.geometry_channels,
        geometry=token_geometry_from_params(
            ctx,
            p.patch_size,
            {
                k: getattr(p, k)
                for k in ("token_stem", "token_tail", "token_grid", "token_positions")
            },
        ),
    )


@register_backbone("dit", params=PatchTransformerParams)
def _build_dit(ctx: BackboneBuildContext, params: PatchTransformerParams) -> nn.Module:
    from spectramr.models.generators.dit_backbone import DiTBackbone

    return _patch_backbone(DiTBackbone, ctx, params, 12)


@register_backbone("uvit", params=PatchTransformerParams)
def _build_uvit(ctx: BackboneBuildContext, params: PatchTransformerParams) -> nn.Module:
    from spectramr.models.generators.uvit_backbone import UViTBackbone

    return _patch_backbone(UViTBackbone, ctx, params, 13)


@register_backbone("diffit", params=PatchTransformerParams)
def _build_diffit(ctx: BackboneBuildContext, params: PatchTransformerParams) -> nn.Module:
    from spectramr.models.generators.diffit_backbone import DiffiTBackbone

    return _patch_backbone(DiffiTBackbone, ctx, params, 12)


@register_backbone("kspace_former", params=KSpaceFormerParams)
def _build_kspace_former(ctx: BackboneBuildContext, params: KSpaceFormerParams) -> nn.Module:
    from spectramr.models.generators.kspace_former_backbone import KSpaceFormerBackbone

    return KSpaceFormerBackbone(
        in_channels=ctx.in_channels,
        out_channels=ctx.out_channels,
        image_size=ctx.side,
        dim=ctx.width,
        depth=_or(params.num_layers, 8),
        heads=_or(params.num_heads, ctx.derived_heads),
        patch_size=_or(params.patch_size, 4),
        mlp_ratio=_or(params.mlp_ratio, 4.0),
        stem_channels=_or(params.stem_channels, 64),
        feature_domain=ctx.feature_domain,
        max_timesteps=params.max_timesteps,
        contrast_emb_dim=ctx.contrast_emb_dim,
        log_scaled_channels=log_scaled_stem_channels(ctx),
        geometry_channels=ctx.geometry_channels,
    )


def _line_backbone(cls: type, ctx: BackboneBuildContext, p: LineTransformerParams) -> nn.Module:
    return cls(
        in_channels=ctx.in_channels,
        out_channels=ctx.out_channels,
        image_size=ctx.side,
        dim=ctx.width,
        depth=_or(p.num_layers, 12),
        heads=_or(p.num_heads, ctx.derived_heads),
        mlp_ratio=_or(p.mlp_ratio, 4.0),
        # The tokenised axis is the acquisition's phase-encode axis; the old default was -1.
        line_axis=_or(ctx.phase_encode_axis, -1),
        feature_domain=ctx.feature_domain,
        max_timesteps=p.max_timesteps,
        contrast_emb_dim=ctx.contrast_emb_dim,
        positions=token_positions_from_params(ctx, p.token_positions),
    )


@register_backbone("kspace_ar", params=LineTransformerParams)
def _build_kspace_ar(ctx: BackboneBuildContext, params: LineTransformerParams) -> nn.Module:
    from spectramr.models.generators.kspace_ar_backbone import KSpaceARBackbone

    return _line_backbone(KSpaceARBackbone, ctx, params)


@register_backbone("kspace_masked", params=LineTransformerParams)
def _build_kspace_masked(ctx: BackboneBuildContext, params: LineTransformerParams) -> nn.Module:
    from spectramr.models.generators.kspace_masked_backbone import KSpaceMaskedBackbone

    return _line_backbone(KSpaceMaskedBackbone, ctx, params)
