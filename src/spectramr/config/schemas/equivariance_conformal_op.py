"""Declarations of the ``equivariance_conformal`` checkpoint operation (equivariance-defect certificate).

Do not add ``from __future__ import annotations``: the models are read at runtime.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EquivarianceConformalOpConfig(BaseModel):
    """The block of the operation YAML; every knob is read by the operation and stamped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(default=0.1, gt=0.0, lt=1.0, description="Mis-coverage rate (0.1 -> 90%).")
    num_rotations_K: int = Field(  # noqa: N815 (the name the retired training block used)
        default=8, ge=1, description="Group elements per defect score."
    )
    group: Literal["SO2", "SE2"] = Field(default="SO2", description="Rotation group of the defect.")
    max_shift_px: int = Field(default=4, ge=0, description="Max integer shift of the SE2 part.")
    seed: int = Field(..., ge=0, description="Base seed of the per-sample rotation draws.")
    exchangeability_test: Literal["ks_test", "none"] = "ks_test"
    exchangeability_split: Literal["within_sample", "held_out"] = Field(
        default="within_sample",
        description="held_out also scores the test loader (data.source.test_index_path).",
    )
    exchangeability_ks_pvalue_threshold: float = Field(default=0.01, gt=0.0, lt=1.0)
    weight_part: Literal["generator"] = Field(
        default="generator",
        description="The strategy calibrated the generator part, not the released/EMA part.",
    )


class EquivarianceConformalReport(BaseModel):
    """The certificate and what it was computed from (written to the operation report)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate: dict[str, Any]
    weights_sha256: str
    weight_part: str
    seed: int
    calibration_manifest_sha256: str
    test_manifest_sha256: str | None
