"""``training.scoring_ladder``: the cohort mask process an upstream baseline is scored on.

Read by ``spectramr_baselines._scoring_ladder.build_scoring_ladder``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, StrictInt, field_validator

from ..acceleration import AccelerationConfigSchema
from ..strictness import StrictSchema


class ScoringLadderConfigSchema(StrictSchema):
    """The cohort reference arm's mask process, copied key for key."""

    undersampling: AccelerationConfigSchema = Field(
        description="The reference arm's `undersampling:` block."
    )
    timesteps: StrictInt = Field(ge=2, description="The reference arm's model_kwargs.timesteps.")
    support: Literal["band", "full"] = Field(
        description=(
            "band: each sample's acquired support, read from the batch field the dataset "
            "publishes; full: every phase-encode line of the grid counts as acquired."
        )
    )

    @field_validator("undersampling", mode="before")
    @classmethod
    def _no_unknown_undersampling_key(cls, value: Any) -> Any:
        # AccelerationConfigSchema drops its DEAD_KEYS; a ladder refuses them too.
        if isinstance(value, Mapping):
            unknown = sorted(set(value) - set(AccelerationConfigSchema.model_fields))
            if unknown:
                raise ValueError(f"unknown undersampling key(s) {unknown}")
        return value
