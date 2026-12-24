"""The closed ``model_kwargs`` key set of a ``**kwargs`` constructor.

A class names its set as ``kwargs_params``; ``constructor_schema.read_schema`` then reads any
other key as UNDECLARED, which the judge refuses for authored YAML and drops from a snapshot.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, create_model

__all__ = ["closed_kwargs_params"]


def closed_kwargs_params(name: str, keys: Iterable[str]) -> type[BaseModel]:
    """A model whose fields are exactly ``keys``; the constructor reads each from ``**kwargs``."""
    config = ConfigDict(extra="forbid", frozen=True)
    return create_model(name, __config__=config, **dict.fromkeys(keys, (Any, None)))
