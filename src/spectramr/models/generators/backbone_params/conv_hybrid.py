"""Params of the convolutional and hybrid image backbones: swin_diff_rec(_kan), nafnet, vision_mamba."""

from __future__ import annotations

from typing import Any

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["MambaParams", "NafNetParams", "SwinDiffRecKANParams", "SwinDiffRecParams"]


class SwinDiffRecParams(BackboneParams):
    channel_mults: list[int] | None = None
    swin_depth: int | None = None
    num_heads: int | None = None
    window_size: int | None = None
    physics_emb_dim: int | None = None


class SwinDiffRecKANParams(SwinDiffRecParams):
    kan_type: str | None = None
    kan_num_grids: int | None = None


class NafNetParams(BackboneParams):
    enc_blk_nums: list[int] | None = None
    middle_blk_num: int | None = None
    dec_blk_nums: list[int] | None = None
    global_residual: bool | None = None


class MambaParams(BackboneParams):
    hidden_dim: int | None = None
    mamba_config: dict[str, Any] | None = None
    spatial_dims: int | None = None
