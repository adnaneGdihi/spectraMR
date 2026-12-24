"""Values a campaign declares itself because the repository has no default (SPEC-LIFECYCLE-001 F4, F5)."""

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["PLACEHOLDER_PREFIX", "LPFTPairSchema", "SourceRetentionSchema"]

#: A value a YAML author leaves for the user to fill in; submit refuses it.
PLACEHOLDER_PREFIX = "REQUIRED:"


class LPFTPairSchema(BaseModel):
    """On a fine-tune arm: the linear-probe arm it follows and the plain fine-tune it is compared to.

    Both names are enabled arms of the campaign; ``refuse_lpft_without_plain_baseline`` checks them
    at submit. The pairing is declared here and never inferred from stage-group names.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lp_arm: str = Field(
        min_length=1, description="The linear-probe arm this arm's checkpoint_from names."
    )
    plain_baseline_arm: str = Field(
        min_length=1,
        description="The role: baseline arm that fine-tunes the same source without the probe.",
    )


class SourceRetentionSchema(BaseModel):
    """What adapting may cost on the source domain: no default, the campaign names both.

    ``max_drop`` is absolute, in each metric's own units, counted toward the direction the metric
    registry declares worse.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    metrics: list[str] = Field(min_length=1)
    max_drop: float = Field(gt=0)
