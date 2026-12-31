"""What the items of a ``solver_items`` manifest hand each seat, record by record.

A seat reads the item as the seats before it leave it: a fill completes the mask, a map solver adds
the maps, a reconstruction turns k-space into an image. :func:`walk_items` follows that on the
records alone; the arrays are read at the solve.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

from spectramr.data.index.solver_items_index import stated_items
from spectramr.data.index.solver_items_record import SolverItem
from spectramr.infrastructure.physics.solver_positions import BEHIND_NETWORK, Position, Refusal
from spectramr.infrastructure.solver_seats.verdict import Condition, Defect, after_fill
from spectramr.models.generators.classical_recon_item_checks import (
    counted,
    item_conditions,
    library_names,
    output_units,
    score_defects,
)
from spectramr.models.generators.classical_recon_items import COMBINED, main_output
from spectramr.models.generators.classical_recon_outputs import returns_maps
from spectramr.models.generators.classical_recon_thermometry import lacks_reference
from spectramr.models.generators.solver_seats_items import NETWORK

__all__ = ["ItemWalk", "walk_items"]

_REFUSALS = {
    "input": Refusal.MISSING_INPUT,
    "sampling": Refusal.WRONG_SAMPLING,
    "phase": Refusal.WRONG_PHASE,
}
_INDEX = "data.source.index_path"


class Declared(NamedTuple):
    """One seat as the arm states it."""

    position: Position
    meta: Mapping[str, Any]
    resolved: Mapping[str, Any]
    given: Mapping[str, Any]
    drift: int | None = None


class ItemWalk:
    """What the records say: conditions by position, defects of the arm, and counts."""

    def __init__(self) -> None:
        self.conditions: dict[Position, dict[Condition, list[str]]] = {}
        self.found: dict[Defect, list[str]] = {}
        self.domains: set[str] = set()
        self.items = self.simulated = 0

    def of(self, position: Position) -> tuple[Condition, ...]:
        """The conditions at ``position``, each with the first item that breaks it."""
        found = self.conditions.get(position, {})
        return tuple(c._replace(text=counted(c.text, i)) for c, i in found.items())

    @property
    def defects(self) -> list[Defect]:
        """What the arm's score or parameters contradict, each once."""
        return [(key, counted(text, items)) for (key, text), items in self.found.items()]


def walk_items(data: Any, seats: Sequence[Declared]) -> ItemWalk:
    """Every record of ``data``'s manifest against ``seats``, in the order they run."""
    walk, known = ItemWalk(), library_names()
    for name, item in stated_items(data.source.index_path):
        walk.items, walk.simulated = walk.items + 1, walk.simulated + item.simulated
        walk.domains.add(item.domain)
        _one_item(walk, name, item, seats, data.solver_items, known)
    return walk


def _one_item(
    walk: ItemWalk,
    name: str,
    item: SolverItem,
    seats: Sequence[Declared],
    block: Any,
    known: frozenset[str],
) -> None:
    now, filled, units, front = item, False, {}, None
    behind: dict[str, str] = {}
    for position, meta, resolved, given, drift in seats:
        in_slot = position is Position.DATA_CONSISTENCY
        # The slot takes the measured item, with the maps in use.
        maps = {"maps": now.arrays["maps"]} if "maps" in now.arrays else {}
        seen = replace(item, arrays={**item.arrays, **maps}) if in_slot else now
        for kind, text in item_conditions(meta, resolved, given, seen, known):
            if kind == "parameter":
                walk.found.setdefault((f"physics.solvers.{position}.params", text), []).append(name)
                continue
            condition = Condition(_REFUSALS[kind], _INDEX, text)
            walk.conditions.setdefault(position, {}).setdefault(condition, []).append(name)
        if lacks := lacks_reference(seen.arrays, drift):
            walk.found.setdefault((_INDEX, lacks), []).append(name)
        if filled and not in_slot and (unfit := after_fill(meta)) is not None:
            walk.conditions.setdefault(position, {}).setdefault(unfit, []).append(name)
        if position in BEHIND_NETWORK:
            behind |= output_units(meta)
        elif not in_slot:
            units |= output_units(meta)
            front = meta
        now, filled = _left(now, position, meta), filled or position is Position.KSPACE_FILL
    for defect in _score(item, units, front, behind, block):
        walk.found.setdefault(defect, []).append(name)


def _left(item: SolverItem, position: Position, meta: Mapping[str, Any]) -> SolverItem:
    """``item`` as the seat at ``position`` leaves it."""
    plane = tuple(a for a in item.axes if a != "sample")
    plane = plane if "row" in plane else (*plane, "row", "column")
    if position is Position.KSPACE_FILL:
        return replace(item, axes=plane, arrays={**item.arrays, "mask": ""})
    if position is Position.COIL_MAPS:
        return replace(item, arrays={**item.arrays, "maps": ""})
    if position is Position.INITIAL_RECON:
        axes = tuple(a for a in plane if a != "coil")
        return replace(item, domain="image", axes=axes, holds="complex")
    return item


def _score(
    item: SolverItem,
    units: Mapping[str, str],
    front: Mapping[str, Any] | None,
    behind: Mapping[str, str],
    block: Any,
) -> list[Defect]:
    """What the scored references ask of the seats and the network; the first is what is trained."""
    key = "data.solver_items.score"
    image = front is None or not returns_maps(front)
    if image and front is None:
        units = {**units, COMBINED: "as_input"}
    refinable = set() if front is None else set(output_units(front)) - {"valid"}
    if image:
        refinable = {NETWORK, COMBINED if front is None else main_output(front)}
        units = {**units, NETWORK: "as_input"}
    every = {**units, **behind}
    found = score_defects("this arm", every, item, block.score, block.up_to)
    primary = item.references.get(block.score[0]) if block.score else None
    if primary is None:
        return [(key, text) for text in found]
    if primary.output not in refinable:
        found.append(
            f"the network refines what the primary reference {block.score[0]!r} describes, one of "
            f"{sorted(refinable)}, not {primary.output!r}"
        )
    elif primary.output in behind:
        found.append(
            f"a solver behind the network returns {primary.output!r} as well: let the primary "
            f"reference state the output {NETWORK!r}"
        )
    return [(key, text) for text in found]
