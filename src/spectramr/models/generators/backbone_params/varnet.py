"""Params of the differentiable variational-network backbones (``diff_varnet``, ``diff_varnet_kan``)."""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["DiffVarNetKANParams", "DiffVarNetParams"]


class DiffVarNetParams(BackboneParams):
    num_cascades: int | None = None
    physics_emb_dim: int | None = None


class DiffVarNetKANParams(DiffVarNetParams):
    kan_type: str | None = None
    kan_num_grids: int | None = None
