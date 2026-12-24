"""The YAML of one checkpoint operation (SPEC-LIFECYCLE-001 X3), read by ``checkpoint_ops.runner``."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CheckpointOpConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: str
    sources: tuple[Path, ...] = Field(min_length=1)
    data: dict[str, Any] = Field(default_factory=dict)
    device: str | None = None
    output: Path | None = None  # default: <run>/operations/<operation>/checkpoints/<source name>
    block: dict[str, Any] = Field(default_factory=dict)  # validated against the op's config type
