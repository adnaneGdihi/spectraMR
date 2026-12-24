"""Per-arm waivers for the batch-layout check (``data.layout_check``)."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from spectramr.config.schemas.enums import BatchLayoutInvariant


class LayoutCheckConfigSchema(BaseModel):
    """The check always runs in report mode; an arm lists the mismatches it expects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    expected_mismatches: dict[
        BatchLayoutInvariant, Annotated[str, StringConstraints(min_length=1)]
    ] = Field(
        default_factory=dict,
        description=(
            "Invariant id -> why this arm legitimately breaks it. A waived check is "
            "recorded as 'waived' with the reason instead of counting as a mismatch. "
            "An id outside BatchLayoutInvariant, or an empty reason, raises at load."
        ),
    )

    def waivers(self) -> dict[str, str]:
        """The waivers keyed by the invariant's string id."""
        return {k.value: v for k, v in self.expected_mismatches.items()}
