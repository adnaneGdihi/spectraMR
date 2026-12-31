"""``training.scan_world``: which blocks a scan world model reads, and in which orders."""

from __future__ import annotations

from pydantic import Field, field_validator, model_validator

from spectramr.core.scan_blocks import BLOCKS, DIRECTIONS

from ..strictness import StrictSchema

__all__ = ["ScanWorldTrainingConfigSchema"]

BLOCK_NAMES, DIRECTION_NAMES = tuple(BLOCKS), tuple(DIRECTIONS)


class ScanWorldTrainingConfigSchema(StrictSchema):
    """Read by ``ScanWorldStrategy``."""

    blocks: list[str] = Field(
        default_factory=lambda: list(BLOCK_NAMES),
        description="Blocks of a session the model reads and predicts; scan and clean always.",
    )
    directions: dict[str, float] = Field(
        default_factory=lambda: dict.fromkeys(DIRECTION_NAMES, 1.0),
        description="Direction to the share of steps trained in it: forward (physics to image), "
        "mapping (image and settings to tissue), backward (image to physics), session (each scan "
        "from its settings and the scans before it), random.",
    )

    @field_validator("blocks")
    @classmethod
    def known_blocks(cls, value: list[str]) -> list[str]:
        if (unknown := sorted(set(value) - set(BLOCK_NAMES))) or len(set(value)) != len(value):
            raise ValueError(
                f"blocks takes distinct names of {BLOCK_NAMES}; got {unknown or value}"
            )
        if missing := {"scan", "clean"} - set(value):
            raise ValueError(
                f"blocks needs {sorted(missing)}: the model's output is the clean image"
            )
        return value

    @model_validator(mode="after")
    def some_direction(self) -> ScanWorldTrainingConfigSchema:
        if unknown := sorted(set(self.directions) - set(DIRECTION_NAMES)):
            raise ValueError(f"directions {unknown} are not of {DIRECTION_NAMES}")
        if min(self.directions.values(), default=0) < 0 or not sum(self.directions.values()):
            raise ValueError("directions needs shares >= 0, at least one above 0")
        return self
