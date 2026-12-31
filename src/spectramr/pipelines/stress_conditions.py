"""The conditions of a stress test: the nominal scan plus what each axis level changes."""

from __future__ import annotations

from itertools import product
from typing import Any, NamedTuple

from spectramr.config.schemas.stress_test import StressConditionSchema, StressSpecSchema

__all__ = ["Condition", "conditions_of", "merged"]

NOMINAL = "nominal"


class Condition(NamedTuple):
    #: ``nominal``, or ``axis=level`` joined by ``+`` on a grid.
    name: str
    change: dict[str, Any]


def merged(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """``over`` laid on ``base``, mapping by mapping."""
    out = dict(base)
    for key, value in over.items():
        old = out.get(key)
        both = isinstance(old, dict) and isinstance(value, dict)
        out[key] = merged(old, value) if both else value
    return out


def _leaves(change: dict[str, Any], path: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    found: set[tuple[str, ...]] = set()
    for key, value in change.items():
        inner = isinstance(value, dict) and value
        found |= _leaves(value, (*path, key)) if inner else {(*path, key)}
    return found


def _change(row: StressConditionSchema) -> dict[str, Any]:
    return {k: v for k, v in row.model_dump().items() if v}


def conditions_of(spec: StressSpecSchema, axes: list[str] | None) -> list[Condition]:
    """The nominal condition first, then one per level (or per combination on a grid)."""
    names = list(spec.axes) if axes is None else axes
    if unknown := sorted(set(names) - set(spec.axes)):
        raise ValueError(
            f"stress-test: --axes {unknown} are not axes of the file: {list(spec.axes)}"
        )
    rows = {a: [(f"{a}={n}", _change(r)) for n, r in spec.axes[a].items()] for a in names}
    if not spec.grid:
        return [Condition(NOMINAL, {}), *(Condition(*row) for a in names for row in rows[a])]
    out = [Condition(NOMINAL, {})]
    for combo in product(*([None, *rows[a]] for a in names)):
        chosen = [row for row in combo if row is not None]
        if not chosen:
            continue
        change: dict[str, Any] = {}
        for name, part in chosen:
            if both := _leaves(change) & _leaves(part):
                raise ValueError(
                    f"stress-test: {name} sets {sorted(both)}, which another axis sets"
                )
            change = merged(change, part)
        out.append(Condition("+".join(name for name, _ in chosen), change))
    return out
