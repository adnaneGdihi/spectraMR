"""The fine-tune anchor (SPEC-LIFECYCLE-001 F5, F6), mounted at ``training.fine_tune``.

Read by ``ParameterPenaltyHook.for_strategy``; ``weight`` has no default on purpose.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["AnchorSchema", "FineTuneSchema"]

_FROZEN: ConfigDict = ConfigDict(extra="forbid", frozen=True)


class AnchorSchema(BaseModel):
    """``fisher`` is EWC (source Fisher from the parent); ``uniform`` is L2-SP (Fisher = 1)."""

    model_config = _FROZEN
    importance: Literal["fisher", "uniform"]
    weight: float = Field(gt=0)
    #: Refuse a parent that lacks (or reshapes) a trainable parameter; default excludes and stamps.
    require_all: bool = False


class FineTuneSchema(BaseModel):
    """``training.fine_tune``: absent ``anchor`` means no penalty."""

    model_config = _FROZEN
    anchor: AnchorSchema | None = None
