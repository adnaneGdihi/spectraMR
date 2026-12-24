"""Params of the windowed-attention and plain-transformer image backbones (no arm declares them yet)."""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["RestormerParams", "SwinIRParams", "SwinTransformerParams", "VisionTransformerParams"]


class VisionTransformerParams(BackboneParams):
    patch_size: int | None = None
    num_heads: int | None = None
    mlp_ratio: float | None = None
    use_conv_stem: bool | None = None


class _Swin(BackboneParams):
    depths: list[int] | None = None
    num_heads: list[int] | None = None
    window_size: int | None = None
    patch_size: int | None = None
    mlp_ratio: float | None = None
    qkv_bias: bool | None = None
    dropout: float | None = None
    attn_drop_rate: float | None = None


class SwinTransformerParams(_Swin):
    """``dropout`` is the class's ``drop_rate``."""


class SwinIRParams(_Swin):
    qk_scale: float | None = None
    drop_path_rate: float | None = None
    patch_norm: bool | None = None
    upscale: int | None = None
    global_residual: bool | None = None


class RestormerParams(BackboneParams):
    num_blocks: int | None = None
    num_refinement_blocks: int | None = None
    num_heads: int | None = None
    ffn_expansion_factor: float | None = None
    bias: bool | None = None
    scale: int | None = None
