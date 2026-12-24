"""Params of the ``hat`` backbone (hybrid attention transformer)."""

from __future__ import annotations

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["HATParams"]


class HATParams(BackboneParams):
    num_layers: int | None = None
    num_heads: int | None = None
    window_size: int | None = None
    cab_weight: float | None = None
    max_timesteps: int | None = None
