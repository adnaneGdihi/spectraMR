"""Config of the degradation picker: which degradations, in what strength, match a target."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from spectramr.config.schemas.severity_axes import SeverityAxis, require_chain_ranges
from spectramr.config.schemas.strictness import StrictSchema

__all__ = ["DegradationPolicyConfig"]


class DegradationPolicyConfig(StrictSchema):
    """Read via ``config.training.degradation_policy``."""

    axes: list[str] = Field(
        min_length=1,
        description="DEGRADATION_REGISTRY axes the policy chooses from; applied in this order.",
    )
    severity_axes: dict[str, SeverityAxis] = Field(
        default_factory=dict,
        description=(
            "Physical range per axis, {start, end, schedule, power}: the strength 0..1 of the "
            "network runs from start to end (gradient_delay in dwell times, rigid_motion in "
            "pixels). An axis without one keeps the range the degradation declares."
        ),
    )
    attributes: list[str] = Field(
        min_length=1,
        description="No-reference metrics that describe quality: the state and the reward.",
    )
    method: Literal["policy_gradient", "regression"] = Field(
        default="policy_gradient",
        description=(
            "'policy_gradient': one-step REINFORCE on the gap closed. 'regression': predict "
            "the axes and strengths that made a simulated target."
        ),
    )
    target: Literal["batch", "simulated"] = Field(
        default="batch",
        description=(
            "'batch': match the descriptors of the batch's target volume. 'simulated': of the "
            "input degraded by a random chain of the axes, so the true chain is known."
        ),
    )
    samples: int = Field(
        default=4, ge=1, description="Chains tried per volume per step by policy_gradient."
    )
    step_cost: float = Field(
        default=0.01, ge=0.0, description="Reward taken off for each axis switched on."
    )
    entropy: float = Field(default=0.01, ge=0.0, description="Entropy bonus weight.")
    intensity_percentile: float = Field(
        default=99.0, gt=0.0, le=100.0, description="Both volumes are divided by this percentile."
    )

    @field_validator("attributes")
    @classmethod
    def _measurable(cls, v: list[str]) -> list[str]:
        from spectramr.core.metrics.registry import MetricsRegistry

        bad = [
            n for n in v
            if not MetricsRegistry.is_registered(n) or MetricsRegistry.requires_reference(n)
        ]  # fmt: skip
        if bad:
            raise ValueError(f"not registered no-reference metrics: {bad}")
        return v

    @field_validator("axes")
    @classmethod
    def _applicable(cls, v: list[str]) -> list[str]:
        from spectramr.core import native_extension

        chain = native_extension.extension_submodule("degradation_policy.axes", "degradation_chain")
        chain.DegradationChain([chain.ChainLink(a, 0.5) for a in v])
        return v

    @model_validator(mode="after")
    def _ranges_belong_to_axes(self) -> DegradationPolicyConfig:
        require_chain_ranges("degradation_policy.severity_axes", self.severity_axes, self.axes)
        return self

    @model_validator(mode="after")
    def _regression_needs_truth(self) -> DegradationPolicyConfig:
        if self.method == "regression" and self.target != "simulated":
            raise ValueError(
                "method: regression learns from known chains; it needs target: simulated"
            )
        return self
