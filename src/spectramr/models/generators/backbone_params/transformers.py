"""Params of the transformer backbones: dit, uvit, diffit, kspace_former, kspace_ar, kspace_masked."""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["KSpaceFormerParams", "LineTransformerParams", "PatchTransformerParams"]


class _Transformer(BackboneParams):
    num_layers: int | None = None
    num_heads: int | None = None
    mlp_ratio: float | None = None
    max_timesteps: int | None = None


class PatchTransformerParams(_Transformer):
    """dit, uvit and diffit: patch tokens, with the token geometry knobs."""

    patch_size: int | None = None
    token_stem: str | None = None
    token_tail: str | None = None
    token_grid: str | None = None
    token_positions: str | None = None


class KSpaceFormerParams(_Transformer):
    patch_size: int | None = None
    stem_channels: int | None = None


class LineTransformerParams(_Transformer):
    """kspace_ar and kspace_masked: one token per phase-encode line (the axis is the acquisition's)."""

    token_positions: str | None = None
