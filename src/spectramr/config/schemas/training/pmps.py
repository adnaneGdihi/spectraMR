"""PMPS training schemas — bundled for the four PMPS phases.

Shared building blocks of the PMPS phases (corruption calibration, paired synthesis,
data-efficiency harness); the mounted blocks live in ``pmps_blocks``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data import AcquisitionParamsSchema

# ----------------------------------------------------------------------
# Phase 1 — TissueDiffusionPretrain.
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Phase 2 — CorruptionCalibration.
# ----------------------------------------------------------------------


class ULFCorruptionConfig(BaseModel):
    """Calibratable ULF corruption operator parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snr_scaling_law: Literal["hoult", "learned"] = Field(default="hoult")
    concomitant_enabled: bool = Field(default=True)
    coil_geometry: Literal["hyperfine_swoop", "siemens_head_8ch", "generic_birdcage"] = Field(
        default="hyperfine_swoop"
    )
    motion_severity: float = Field(default=0.1, ge=0.0, le=1.0)
    reconstruction_artifact_severity: float = Field(default=0.05, ge=0.0, le=1.0)


class HFCorruptionConfig(BaseModel):
    """Calibratable HF corruption operator parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rician_noise_sigma: float = Field(default=0.02, ge=0.0, le=1.0)
    bias_field_severity: float = Field(default=0.05, ge=0.0, le=1.0)
    motion_severity: float = Field(default=0.01, ge=0.0, le=1.0)


class MMDConfig(BaseModel):
    """MMD configuration for paired-distribution calibration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_extractor: Literal["pixel", "vgg16_imagenet", "vgg16_medical", "dino"] = Field(
        default="pixel"
    )
    kernel_bandwidths: list[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0])
    per_contrast_weights: dict[str, float] = Field(
        default_factory=lambda: {"T1w": 1.0, "T2w": 1.0, "FLAIR": 1.0, "PDw": 1.0}
    )

    @field_validator("kernel_bandwidths")
    @classmethod
    def _check_bandwidths(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("kernel_bandwidths must be a non-empty list.")
        if any(b <= 0 for b in v):
            raise ValueError("kernel_bandwidths must all be > 0.")
        return v


# ----------------------------------------------------------------------
# Phase 3 — PairedSynthesis.
# ----------------------------------------------------------------------


# ONE definition of an acquisition tuple, not two. This was a re-declaration of
# `AcquisitionParamsSchema` (config/schemas/data.py) with the same eight fields, the same
# types and the same defaults -- except `contrast_type`, whose Literal omitted
# `diffusion_weighted`. So the identical acquisition dict validated as a `data:` entry and
# was REJECTED as a PMPS protocol: two spellings of one concept that agreed until they did
# not (issue #828, the shape pitfall #13b describes for loss-weight resolvers).
#
# The data-layer schema is elected because it is the wider of the two (narrowing would
# invalidate the 4 configs using `diffusion_weighted`) and because this module's own test,
# `tests/unit/config/test_pmps_schema_dispatch.py`, already imports IT rather than the local
# copy. Aliasing only widens what PMPS accepts; nothing that validated before stops.
#
# The name is kept so `fixed_protocols` and `__all__` are unchanged for callers.
AcquisitionParam = AcquisitionParamsSchema


class ProtocolSamplingConfig(BaseModel):
    """How synthesis chooses (P_ULF, P_HF) per emitted pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["fixed", "uniform_over_corpus", "site_balanced"] = Field(default="site_balanced")
    fixed_protocols: list[AcquisitionParam] = Field(default_factory=list)
    site_weights: dict[str, float] = Field(default_factory=dict)


class SynthesisTissuePriorConfig(BaseModel):
    """The frozen Phase-1 prior Stage C reverse-samples, and the schedule it was trained on.

    The checkpoint stores weights only, so the architecture and the diffusion schedule are
    restated here and must equal the Stage-A arm's ``model.model_kwargs`` and
    ``training.diffusion``; ``prediction_type`` is the objective Stage A trained (``sample``
    when it declares no ``prediction_type``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    checkpoint: Path
    part: Literal["generator", "ema"]
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    timesteps: int = Field(ge=1)
    noise_schedule: Literal["linear", "cosine"]
    beta_start: float = Field(default=1e-4, gt=0.0)
    beta_end: float = Field(default=0.02, gt=0.0)
    prediction_type: Literal["sample", "epsilon"]


class SynthesisCorruptionConfig(BaseModel):
    """The frozen Phase-2 operators: the calibrated ULF operator and the declared HF one.

    ``ulf_model_kwargs`` must equal the Stage-B arm's ``model.model_kwargs``: the operator's
    base noise level is derived from them and is not in its state dict.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    checkpoint: Path
    part: Literal["generator", "ema"]
    ulf_model_kwargs: dict[str, Any] = Field(default_factory=dict)
    hf: HFCorruptionConfig = Field(default_factory=HFCorruptionConfig)


# ----------------------------------------------------------------------
# Phase 4 — DataEfficiencyHarness.
# ----------------------------------------------------------------------


class DataEfficiencySettingConfig(BaseModel):
    """One cell of the harness experiment grid."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    n_real: int = Field(default=10, ge=0)
    n_synthetic: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=100, ge=1)


__all__ = [
    "AcquisitionParam",
    "DataEfficiencySettingConfig",
    "HFCorruptionConfig",
    "MMDConfig",
    "ProtocolSamplingConfig",
    "SynthesisCorruptionConfig",
    "SynthesisTissuePriorConfig",
    "ULFCorruptionConfig",
]
