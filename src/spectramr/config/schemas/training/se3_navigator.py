r"""Schema for the SE(3)-equivariant DC-navigator (B-3 of the VF campaign).

Mounted under ``training_mode == 'se3_equivariant_navigator'``. The navigator's
architecture (layers, state size, sample rate, harmonics) is ``model.model_kwargs``;
this block carries only what the strategy reads.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..renames import reject_renamed_keys


class SE3NavigatorConfig(BaseModel):
    """SE(3)-navigator hyperparameters (``training.se3_equivariant_navigator`` block)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("training.se3_equivariant_navigator"))  # type: ignore[arg-type]
    )

    group: Literal["SO3", "SE3"] = Field(default="SE3")
    lambda_se3_equivariance: float = Field(
        default=0.0,
        ge=0.0,
        description="Weight on the SE(3)-equivariance-defect monitoring loss "
        "(read by SE3EquivariantNavigatorStrategy; lives here, not on the "
        "extra='ignore' reconstruction-loss block where it was silently dropped).",
    )
    equivariance_num_rotations: int = Field(
        default=8,
        ge=1,
        description="Random SO(3) rotations the equivariance defect is averaged over.",
    )
    equivariance_reduction: Literal["mean", "sum"] = Field(
        default="mean",
        description="Reduction of the defect over the sampled rotations.",
    )


__all__ = ["SE3NavigatorConfig"]
