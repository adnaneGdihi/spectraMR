"""Refuse an arm that sets a seed field the handler does not control, when it opted in."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

from spectramr.core.seed_streams import UNCONTROLLED_SEED_FIELDS


def _walk(node: Any, path: str) -> Iterator[tuple[str, BaseModel]]:
    if isinstance(node, BaseModel):
        yield path, node
        # __dict__, not getattr: reading a deprecated field would emit its DeprecationWarning.
        for name, value in node.__dict__.items():
            yield from _walk(value, f"{path}.{name}" if path else name)
    elif isinstance(node, (list, tuple)):
        for i, item in enumerate(node):
            yield from _walk(item, f"{path}[{i}]")
    elif isinstance(node, dict):
        for key, item in node.items():
            yield from _walk(item, f"{path}.{key}")


def uncontrolled_seed_fields_set(settings: Any) -> list[tuple[str, str]]:
    """``(config path, "Class.field")`` for each registered uncontrolled seed field the arm declares."""
    return [
        (f"{path}.{field}", key)
        for path, node in _walk(settings, "")
        for key in UNCONTROLLED_SEED_FIELDS
        for cls, field in [key.split(".")]
        if type(node).__name__ == cls and field in node.model_fields_set
    ]


def refuse_uncontrolled_seeds(settings: Any) -> None:
    """With ``run.seeds.strict`` on, raise naming each declared uncontrolled seed field."""
    if not settings.run.seeds.strict:
        return
    found = uncontrolled_seed_fields_set(settings)
    if not found:
        return
    lines = []
    for path, key in found:
        spec = UNCONTROLLED_SEED_FIELDS[key]
        use = (
            f"declare run.seeds.{spec.seeds_key} instead"
            if spec.seeds_key
            else "uncontrolled: not reproducible by run.seeds"
        )
        lines.append(f"  {path}: {use} ({spec.reason})")
    raise ValueError(
        "run.seeds.strict refuses seed fields the handler does not control:\n" + "\n".join(lines)
    )
