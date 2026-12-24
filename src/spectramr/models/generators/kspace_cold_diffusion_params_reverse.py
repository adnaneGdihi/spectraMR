"""Reverse loop, sampler and output knobs of the k-space cold-diffusion generator.

Every field is optional: ``None`` is undeclared, and a constructor keeps its own default.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

__all__ = [
    "OutputFields",
    "ReverseFields",
    "SamplerFields",
]


class ReverseFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    cross_horizon_weights: Any | None = None

    reverse_clip_ratio: float | None = None

    reverse_dc: str | None = None

    reverse_dc_trust: str | None = None

    reverse_decay_envelope: str | None = None

    reverse_freeze_from_acceleration: int | None = None

    reverse_integrity_check: str | None = None

    reverse_noise_order: Any | None = None

    reverse_observed_input: str | None = None

    reverse_projection: str | None = None

    reverse_refine_alpha: float | None = None

    reverse_sampling_mode: str | None = None

    reverse_support_radius: int | None = None


class SamplerFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    eval_noise_level: Any | None = None

    inference_sampler: Any | None = None

    legacy_checkpoint_markers: dict[str, Any] | None = None

    legacy_checkpoint_timesteps: Any | None = None

    noise_type: Any | None = None

    sampler: Any | None = None

    sampler_seed: int | None = None

    sampler_sigma: float | None = None

    selection_rule: str | None = None

    timestep_embedding_scale: str | None = None

    timesteps: int | None = None

    train_noise_level: Any | None = None


class OutputFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    output_kspace_clip_ratio: float | None = None

    output_kspace_clip_reference: str | None = None

    output_residual: str | None = None
