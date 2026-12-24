"""Geometry, data-consistency and acceleration knobs of the k-space cold-diffusion generator.

Every field is optional: ``None`` is undeclared, and a constructor keeps its own default.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

__all__ = [
    "AccelerationFields",
    "DCFields",
    "GeometryFields",
]


class GeometryFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    kspace_geometry_planes: list | None = None

    kspace_pe_gap_rule: Any | None = None

    phase_encode_axis: Any | None = None

    radial_band_gain_bands: int | None = None

    radial_band_gain_max_log: Any | None = None

    radial_band_gain_time_embed_dim: int | None = None

    radial_band_tokens_bands: int | None = None

    radial_band_tokens_dim: Any | None = None

    radial_band_tokens_max_log: Any | None = None
    radial_band_tokens_rungs: Any | None = None
    kspace_geometry_gain_planes: Any | None = None


class DCFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    dc_guard_radius: Any | None = None

    dc_method: Any | None = None

    dc_noise_sigma_source: Any | None = None

    dc_passthrough_center_size: Any | None = None

    dc_weight: Any | None = None

    ta_fsdc_acs_taper: str | None = None

    use_dc: Any | None = None

    wiener_floor: Any | None = None

    wiener_learnable_beta: bool | None = None


class AccelerationFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    acceleration_config: Any | None = None

    acceleration_params: Any | None = None

    acceleration_type: Any | None = None

    base_acceleration: Any | None = None

    center_fraction: Any | None = None

    enable_dynamic_mask: Any | None = None

    enforce_nested: Any | None = None

    mask_direction: Any | None = None

    max_acceleration: Any | None = None

    min_center_fraction: Any | None = None

    nested_tolerance: Any | None = None

    schedule_kwargs: Any | None = None

    schedule_type: Any | None = None

    seed: Any | None = None

    train_identity_rung: Any | None = None
