"""Declarations of the ``r1_conformal`` checkpoint operation (R1 conformal diagnostic coverage).

Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class R1ConformalOpConfig(BaseModel):
    """The block of the operation YAML; every knob is read by the operation and stamped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(default=0.1, gt=0.0, lt=1.0, description="Mis-coverage rate (0.1 -> 90%).")
    score_fn: str = Field(
        default="absolute_residual",
        description="Non-conformity score of the calibration-score registry; an unknown name raises.",
    )
    marker_basis_path: str | None = Field(
        default=None, description="(N, k) complex marker basis; required by score_fn vf_residual."
    )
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
    seed: int = Field(
        ..., ge=0, description="Seed of the subject split into calibration and test halves."
    )
    weight_part: Literal["generator"] = Field(
        default="generator", description="The strategy calibrated the generator part."
    )

    @model_validator(mode="after")
    def _vf_residual_needs_its_basis(self) -> "R1ConformalOpConfig":
        if self.score_fn == "vf_residual" and self.marker_basis_path is None:
            raise ValueError("score_fn 'vf_residual' requires marker_basis_path.")
        return self


class R1ConformalReport(BaseModel):
    """The certificate and what it was computed from (written to the operation report)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate: dict[str, Any]
    weights_sha256: str
    weight_part: str
    seed: int
    calibration_manifest_sha256: str
