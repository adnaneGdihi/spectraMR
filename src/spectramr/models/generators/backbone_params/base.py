"""The base of every backbone params model: closed, frozen, every field optional."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

__all__ = ["BackboneParams"]


class BackboneParams(BaseModel):
    """A key outside the fields is refused: the node declares exactly what the builder reads."""

    model_config = ConfigDict(extra="forbid", frozen=True)
