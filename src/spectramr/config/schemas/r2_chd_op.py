"""Declarations of the ``r2_chd`` checkpoint operation (calibrated hallucination detection).

Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class R2CHDOpConfig(BaseModel):
    """The block of the operation YAML; every knob is read by the operation and stamped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    beta: float = Field(default=0.05, gt=0.0, lt=1.0, description="Target false-positive rate.")
    delta: float = Field(default=0.001, gt=0.0, lt=1.0, description="DKW confidence slack.")
    n_calibration: int = Field(
        default=500,
        ge=10,
        description="Calibration images; the run raises when the half holds fewer.",
    )
    foreground_threshold: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description="Score only pixels above this fraction of the peak.",
    )
    seed: int = Field(..., ge=0, description="Seed of the subject split into calibration and test.")
    weight_part: Literal["generator"] = Field(default="generator")


class R2CHDReport(BaseModel):
    """The certificate and what it was computed from (written to the operation report)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate: dict[str, Any]
    weights_sha256: str
    weight_part: str
    seed: int
    calibration_manifest_sha256: str
