"""Declarations of the ``phys_residual_conformal`` checkpoint operation (PR-CC certificate).

Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PhysResidualConformalOpConfig(BaseModel):
    """The block of the operation YAML; every knob is read by the operation and stamped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(default=0.1, gt=0.0, lt=1.0, description="Mis-coverage rate (0.1 -> 90%).")
    tr_ms: float = Field(..., gt=0.0, description="Repetition time TR (ms) for the re-render.")
    te_ms: float = Field(..., gt=0.0, description="Echo time TE (ms) for the re-render.")
    ti_ms: float = Field(default=0.0, ge=0.0, description="Inversion time TI (ms); IR/FLAIR.")
    contrast_type: Literal[
        "spin_echo", "se", "t2", "inversion_recovery", "ir", "flair", "gradient_echo"
    ] = "spin_echo"
    stratify_by: Literal["none", "b0"] = "none"
    calibration_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    default_b0: float = Field(
        ..., gt=0.0, description="Field strength (T) when a batch carries none."
    )
    seed: int = Field(..., ge=0, description="Seeds the process before the calibration pass.")
    weight_part: Literal["generator"] = Field(
        default="generator",
        description="The strategy loads the generator part, not the released/EMA part.",
    )


class PhysResidualConformalReport(BaseModel):
    """The certificate and what it was computed from (written to the operation report)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate: dict[str, Any]
    weights_sha256: str
    weight_part: str
    seed: int
    default_b0: float
    calibration_manifest_sha256: str
