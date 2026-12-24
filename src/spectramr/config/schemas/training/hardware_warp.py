"""Hardware-warp calibration schema (``training_mode: hardware_warp_calibration``).

A scanner's gradient-nonlinearity and static-field displacement form a harmonic-gradient warp
that repeat sessions of one head observe through the commutator of the head motion with the
warp (:mod:`spectramr.infrastructure.physics.hardware_warp_commutator`). The calibration is a
frozen-parameter least-squares fit, so this schema carries no optimizer knobs: it names the
harmonic band, the ball the basis is orthonormalized on, the identifiability floor the Tier-1
audit enforces, the pose set the fit consumes and the artifact it writes, and the scanner
identity the artifact is labelled with. A vendor pipeline may already apply a partial
gradient-nonlinearity correction, so the estimate is a residual that is only meaningful per
unit and software version.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HardwareWarpCalibrationConfig(BaseModel):
    """``training.hardware_warp_calibration``: the knobs of ``HardwareWarpCalibrationStrategy``."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    max_degree: int = Field(default=4, ge=2, le=8, description="Highest solid-harmonic degree.")
    min_degree: int = Field(
        default=2,
        ge=1,
        description="Lowest degree; 1 is the constant-field gauge of the scanner frame.",
    )
    ball_radius_mm: float = Field(
        default=100.0, gt=0, description="Radius of the orthonormalization ball, in mm."
    )
    basis_points_per_axis: int = Field(
        default=9,
        ge=5,
        le=41,
        description="Cubic-grid resolution per axis of the ball point cloud.",
    )
    identifiability_floor: float = Field(
        default=1e-4,
        gt=0,
        description="Smallest per-degree identifiability constant the pose set must reach.",
    )
    pose_set_path: Path = Field(..., description="JSON pose set of the repeat-session pairs.")
    artifact_path: Path = Field(..., description="Where {coeffs, covariance, ...} is written.")
    readout_term: Literal["off"] = Field(
        default="off", description="Only 'off' exists; the pose-set contract cannot estimate it."
    )
    unit_id: str = Field(
        ..., min_length=1, description="Scanner unit the artifact is labelled with."
    )
    software_version: str = Field(..., min_length=1, description="Vendor software version.")

    @model_validator(mode="after")
    def _degree_band_is_ordered(self) -> HardwareWarpCalibrationConfig:
        if self.min_degree > self.max_degree:
            raise ValueError(
                f"min_degree ({self.min_degree}) must not exceed max_degree ({self.max_degree})."
            )
        return self


__all__ = ["HardwareWarpCalibrationConfig"]
