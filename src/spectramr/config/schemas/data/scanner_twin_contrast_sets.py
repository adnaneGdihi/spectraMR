"""``data.scanner_twin.contrast_sets``: sessions whose protocols differ from patient to patient."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.scanner_twin_tissue import asl_pairs

__all__ = ["ScannerTwinContrastSetsSchema", "check_contrast_sets"]


class ScannerTwinContrastSetsSchema(BaseModel):
    """A session scans the ``required`` protocols and draws the others of its anatomy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    count: tuple[int, int] = Field(
        description="Lowest and highest number of input contrasts of a session, the required "
        "ones included; drawn uniformly."
    )
    required: list[str] = Field(
        default_factory=list,
        description="Protocols every session scans, such as the localiser.",
    )

    @model_validator(mode="after")
    def ordered(self) -> ScannerTwinContrastSetsSchema:
        low, high = self.count
        if not 1 <= low <= high or high < len(self.required) or low < len(self.required):
            raise ValueError(
                f"scanner_twin.contrast_sets.count {self.count} needs 1 <= low <= high, and at "
                f"least the {len(self.required)} required protocols"
            )
        if len(set(self.required)) != len(self.required):
            raise ValueError(f"scanner_twin.contrast_sets.required repeats: {self.required}")
        return self


def check_contrast_sets(config: Any) -> None:
    """Refuse protocols no session scans and counts no set can have."""
    if (block := config.contrast_sets) is None:
        return
    for anatomy, names in config.protocol_of.items():
        inputs = [name for name in names if name != config.target_protocol]
        if unknown := sorted(set(block.required) - set(inputs)):
            raise ValueError(
                f"scanner_twin.contrast_sets.required {unknown} are not input protocols of "
                f"protocol_of.{anatomy} {inputs}"
            )
        if block.count[1] > len(inputs):
            raise ValueError(
                f"scanner_twin.contrast_sets.count {block.count} is above the {len(inputs)} input "
                f"protocols of protocol_of.{anatomy}"
            )
        if asl_pairs(config, anatomy) is not None:
            raise ValueError(
                "scanner_twin.contrast_sets does not draw the two halves of a labelling pair together"
            )
