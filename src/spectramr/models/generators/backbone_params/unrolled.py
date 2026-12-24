"""Params of the unrolled and solver baselines: ``e2e_varnet``, ``modl`` and ``classical_sense``."""

from __future__ import annotations

from typing import Literal

from spectramr.models.generators.backbone_params.base import BackboneParams

__all__ = ["ClassicalSenseParams", "E2EVarNetParams", "ModlParams"]


class E2EVarNetParams(BackboneParams):
    num_cascades: int | None = None
    base_channels: int | None = None
    depth: int | None = None
    sens_maps: Literal["estimated", "provided"] | None = None
    sens_base_channels: int | None = None
    sens_depth: int | None = None


class ModlParams(BackboneParams):
    num_cascades: int | None = None
    num_cg_iterations: int | None = None
    base_channels: int | None = None
    num_layers: int | None = None
    lambda_init: float | None = None


class ClassicalSenseParams(BackboneParams):
    """Nothing defaults: the solver's own rules report a missing or unread knob."""

    regularization: str | None = None
    regularization_weight: float | None = None
    num_iterations: int | None = None
    step_size: float | None = None
    wavelet: str | None = None
    num_wavelet_levels: int | None = None
