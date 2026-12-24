"""Registered builders for the convolutional and unrolled backbones ``FourierBridgeNetwork`` built inline.

Each reads the bridge's ``UNetConfig`` and declared image size from the build context and its
own knobs from its params model.
"""

from __future__ import annotations

import torch.nn as nn

from spectramr.models.generators.backbone_builders import (
    BackboneBuildContext,
    register_backbone,
)
from spectramr.models.generators.backbone_capabilities import BackboneCapabilities
from spectramr.models.generators.backbone_params import (
    ComplexUNetParams,
    DiffVarNetKANParams,
    DiffVarNetParams,
    MambaParams,
    NafNetParams,
    SwinDiffRecKANParams,
    SwinDiffRecParams,
    UNetParams,
)

_REFUSES = BackboneCapabilities(refuses_ignored_contrast=True)
_CONTRAST_BLIND = BackboneCapabilities(reads_contrast=False, refuses_ignored_contrast=True)


def _complex_unet(ctx: BackboneBuildContext, params: ComplexUNetParams) -> nn.Module:
    from spectramr.models.generators.complex_unet import ComplexUNet

    # k-space is periodic, so the default padding is circular whichever domain the bridge runs in.
    padding_mode = params.padding_mode or "circular"
    declared = {} if params.phase_safe_dim is None else {"phase_safe_dim": params.phase_safe_dim}
    cfg = ctx.config
    # feature_domain is explicit so it reaches only the backbone that consumes it (pitfall #16).
    return ComplexUNet(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        features=cfg.features,
        time_embedding_dim=ctx.time_embedding_dim,
        img_size=ctx.declared_img_size,
        padding_mode=padding_mode,
        feature_domain=ctx.feature_domain,
        **ctx.bound,
        **declared,
        # Built inside a Fourier bridge, so the bridge's width is the one attention_plan judges.
        bridge_out_channels=cfg.out_channels,
    )


@register_backbone("complex_unet", capabilities=_REFUSES, params=ComplexUNetParams)
def _build_complex_unet(ctx: BackboneBuildContext, params: ComplexUNetParams) -> nn.Module:
    return _complex_unet(ctx, params)


@register_backbone("unet", capabilities=_REFUSES, params=UNetParams)
def _build_unet(ctx: BackboneBuildContext, params: UNetParams) -> nn.Module:
    if not ctx.use_complex_conv:
        from spectramr.models.reconstruction.unet import UNet

        return UNet(ctx.config)
    # A declared complex conv (#1359) runs the complex backbone, so the declaration is honoured.
    return _complex_unet(ctx, params)


def _swin(cls: type, ctx: BackboneBuildContext, params: SwinDiffRecParams) -> nn.Module:
    cfg = ctx.config
    declared = {
        name: value
        for name, value in (
            ("channel_mults", params.channel_mults),
            ("swin_depth", params.swin_depth),
            ("swin_heads", params.num_heads),
            ("swin_window_size", params.window_size),
            ("physics_emb_dim", params.physics_emb_dim),
            ("kan_type", getattr(params, "kan_type", None)),
            ("kan_num_grids", getattr(params, "kan_num_grids", None)),
        )
        if value is not None
    }
    if ctx.forwarded_complex_conv is not None and cls.__name__ == "SwinDiffRec":
        declared["use_complex_conv"] = ctx.forwarded_complex_conv
    return cls(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        image_size=ctx.declared_img_size,
        base_channels=cfg.features[0],
        dropout=cfg.dropout,
        **declared,
    )


@register_backbone("swin_diff_rec", capabilities=_REFUSES, params=SwinDiffRecParams)
def _build_swin_diff_rec(ctx: BackboneBuildContext, params: SwinDiffRecParams) -> nn.Module:
    from spectramr.models.generators.swin_diff_rec import SwinDiffRec

    return _swin(SwinDiffRec, ctx, params)


def _varnet(cls: type, ctx: BackboneBuildContext, params: DiffVarNetParams) -> nn.Module:
    cfg = ctx.config
    declared = {
        name: value
        for name, value in (
            ("num_unrolls", params.num_cascades),
            ("physics_emb_dim", params.physics_emb_dim),
            ("kan_type", getattr(params, "kan_type", None)),
            ("kan_num_grids", getattr(params, "kan_num_grids", None)),
        )
        if value is not None
    }
    return cls(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        image_size=ctx.declared_img_size,
        base_channels=cfg.features[0],
        dropout=cfg.dropout,
        **declared,
    )


@register_backbone("diff_varnet", capabilities=_REFUSES, params=DiffVarNetParams)
def _build_diff_varnet(ctx: BackboneBuildContext, params: DiffVarNetParams) -> nn.Module:
    from spectramr.models.generators.diff_varnet import DiffVarNet

    return _varnet(DiffVarNet, ctx, params)


@register_backbone("swin_diff_rec_kan", capabilities=_CONTRAST_BLIND, params=SwinDiffRecKANParams)
def _build_swin_diff_rec_kan(
    ctx: BackboneBuildContext, params: SwinDiffRecKANParams
) -> nn.Module:
    from spectramr.models.generators.swin_diff_rec_kan import SwinDiffRecKAN

    return _swin(SwinDiffRecKAN, ctx, params)


@register_backbone("diff_varnet_kan", capabilities=_CONTRAST_BLIND, params=DiffVarNetKANParams)
def _build_diff_varnet_kan(ctx: BackboneBuildContext, params: DiffVarNetKANParams) -> nn.Module:
    from spectramr.models.generators.diff_varnet_kan import DiffVarNetKAN

    return _varnet(DiffVarNetKAN, ctx, params)


@register_backbone("nafnet", capabilities=_REFUSES, params=NafNetParams)
def _build_nafnet(ctx: BackboneBuildContext, params: NafNetParams) -> nn.Module:
    from spectramr.models.generators.nafnet_generator import NAFNetGenerator

    cfg = ctx.config
    declared = {name: value for name, value in params.model_dump().items() if value is not None}
    if ctx.forwarded_complex_conv is not None:
        declared["use_complex_conv"] = ctx.forwarded_complex_conv
    return NAFNetGenerator(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        width=cfg.features[0],
        # Declares the generator's contrast width so it projects instead of shape-erroring on
        # the first contrast-conditioned forward; NAFNet derives its own time_embedding_dim.
        contrast_emb_dim=getattr(cfg, "time_dim", None),
        **declared,
    )


@register_backbone("vision_mamba", capabilities=_REFUSES, params=MambaParams)
def _build_mamba_unet(ctx: BackboneBuildContext, params: MambaParams) -> nn.Module:
    from spectramr.models.generators.mamba_unet import MambaUNet

    cfg = ctx.config
    mamba_config = dict(params.mamba_config or {})
    mamba_config.setdefault("d_state", 128 if params.hidden_dim is None else params.hidden_dim)
    mamba_config.setdefault("expand", 2)
    extra = {} if params.spatial_dims is None else {"spatial_dims": params.spatial_dims}
    if ctx.forwarded_complex_conv is not None:
        extra["use_complex_conv"] = ctx.forwarded_complex_conv
    return MambaUNet(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        features=list(cfg.features),
        mamba_config=mamba_config,
        # The generator's width never reached this backbone; its own default is kept.
        time_embedding_dim=256,
        contrast_emb_dim=getattr(cfg, "time_dim", None),
        **extra,
    )
