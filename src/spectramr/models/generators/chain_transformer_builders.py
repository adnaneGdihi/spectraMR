"""Registered builders for the transformer backbones ``FourierBridgeNetwork`` built inline."""

from __future__ import annotations

import torch.nn as nn

from spectramr.models.generators.backbone_builders import (
    BackboneBuildContext,
    register_backbone,
)
from spectramr.models.generators.backbone_capabilities import BackboneCapabilities
from spectramr.models.generators.backbone_params import (
    RestormerParams,
    SwinIRParams,
    SwinTransformerParams,
    VisionTransformerParams,
)

_TIME_BLIND = BackboneCapabilities(
    reads_timestep=False, reads_contrast=False, refuses_ignored_contrast=True
)


def _square(img_size):
    """The upstream constructors take one int side, not a tuple."""
    return img_size[0] if isinstance(img_size, (tuple, list)) else img_size


def _declared(params, **renames: str) -> dict:
    """The params a node declared, under the class's own names (``renames``: node name -> class name)."""
    return {
        renames.get(name, name): value
        for name, value in params.model_dump().items()
        if value is not None
    }


@register_backbone("vision_transformer", capabilities=_TIME_BLIND, params=VisionTransformerParams)
def _build_vision_transformer(
    ctx: BackboneBuildContext, params: VisionTransformerParams
) -> nn.Module:
    from spectramr.models.generators.vision_transformer import VisionTransformer

    cfg = ctx.config
    declared = {"patch_size": 16, "num_heads": 8, **_declared(params)}
    return VisionTransformer(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        img_size=_square(ctx.declared_img_size),
        embed_dim=cfg.features[0],
        depth=cfg.depth,
        dropout=cfg.dropout,
        **declared,
    )


@register_backbone("swin_transformer", capabilities=_TIME_BLIND, params=SwinTransformerParams)
def _build_swin_transformer(
    ctx: BackboneBuildContext, params: SwinTransformerParams
) -> nn.Module:
    from spectramr.models.generators.swin_transformer_generator import SwinTransformerGenerator

    cfg = ctx.config
    embed_dim = cfg.features[0]
    h0 = max(1, embed_dim // 16)
    declared = {
        "depths": (2, 2, 6, 2),
        "num_heads": (h0, h0 * 2, h0 * 4, h0 * 8),
        "window_size": 7,
        **_declared(params, dropout="drop_rate"),
    }
    return SwinTransformerGenerator(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        img_size=_square(ctx.declared_img_size),
        embed_dim=embed_dim,
        **declared,
    )


@register_backbone("restormer", capabilities=_TIME_BLIND, params=RestormerParams)
def _build_restormer(ctx: BackboneBuildContext, params: RestormerParams) -> nn.Module:
    from spectramr.models.generators.restormer_generator import RestormerGenerator

    cfg = ctx.config
    declared = {
        "num_blocks": 6,
        "num_refinement_blocks": 6,
        "heads": 8,
        "ffn_expansion_factor": 2.66,
        "bias": False,
        **_declared(params, num_heads="heads"),
    }
    return RestormerGenerator(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        dim=cfg.features[0],
        **declared,
    )


@register_backbone("swinir", capabilities=_TIME_BLIND, params=SwinIRParams)
def _build_swinir(ctx: BackboneBuildContext, params: SwinIRParams) -> nn.Module:
    from spectramr.models.generators.swinir_generator import SwinIRGenerator

    cfg = ctx.config
    embed_dim = cfg.features[0]
    h0 = max(1, embed_dim // 16)
    declared = _declared(params, dropout="drop_rate")
    depths = tuple(declared.pop("depths", (6, 6, 6, 6)))
    heads = declared.pop("num_heads", None)
    return SwinIRGenerator(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        in_chans=cfg.in_channels,
        img_size=_square(ctx.declared_img_size),
        embed_dim=embed_dim,
        depths=depths,
        num_heads=tuple(heads) if heads is not None else (h0,) * len(depths),
        window_size=declared.pop("window_size", 8),
        **declared,
    )
