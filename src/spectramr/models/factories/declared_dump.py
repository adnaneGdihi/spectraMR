"""A ``model_dump()`` that still knows which fields the arm declared."""

from __future__ import annotations

from typing import Any


class DeclaredDump(dict):
    """A plain dict, so models that call ``.get`` keep working, carrying ``model_fields_set``.

    A bare dump cannot tell a declared ``density_power`` from the schema default, so the
    undersampling resolver ran its 1.6 literal for any declared value.
    """

    model_fields_set: frozenset[str]


def dump_declared(value: Any) -> Any:
    """``value.model_dump()`` with the declared-field set attached; non-models pass through."""
    if not hasattr(value, "model_dump"):
        return value
    dumped = DeclaredDump(value.model_dump())
    dumped.model_fields_set = frozenset(getattr(value, "model_fields_set", ()))
    return dumped
