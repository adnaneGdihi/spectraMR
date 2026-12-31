"""What a loader of slices hands each seat: k-space with its mask and maps, or a contrast series."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from spectramr.infrastructure.physics.solver_positions import BEHIND_NETWORK, Position, Refusal
from spectramr.infrastructure.solver_seats.fit_rules import input_refusal
from spectramr.infrastructure.solver_seats.requirements import (
    array_defects,
    axis_defects,
    map_defects,
    sampling_defects,
    serves_maps,
)
from spectramr.infrastructure.solver_seats.verdict import Condition, after_fill
from spectramr.models.generators.classical_recon_axes import serves_images
from spectramr.models.generators.classical_recon_noncartesian import off_grid
from spectramr.models.generators.classical_recon_outputs import refuse_undeliverable
from spectramr.models.generators.classical_recon_volumes import mask_is_region, solves_volume

__all__ = ["KSPACE", "SERIES", "PlaneState", "plane_conditions"]

#: The two kinds of batch: undersampled k-space, and the images of a quantitative series.
KSPACE = "kspace"
SERIES = "series"
_ITEMS = "data.dataset_type: solver_items"


@dataclass
class PlaneState:
    """What the seats before this one changed."""

    settings: Any
    route: str
    maps: bool = field(init=False)
    filled: bool = False

    def __post_init__(self) -> None:
        self.maps = serves_maps(self.settings.data)

    @property
    def coils(self) -> int | None:
        """The loader's coils, when the config states them."""
        channels = self.settings.data.domain.target_channels
        return None if not channels else int(channels) // 2

    def after(self, position: Position) -> None:
        """Take over what the seat at ``position`` gives."""
        self.filled |= position is Position.KSPACE_FILL
        self.maps |= position is Position.COIL_MAPS


def plane_conditions(
    state: PlaneState, position: Position, meta: Mapping[str, Any], params: Mapping[str, Any]
) -> list[Condition]:
    """Every requirement of ``meta`` at ``position`` this arm's loader does not meet."""
    name, key = meta["name"], f"physics.solvers.{position}"
    data = state.settings.data
    missing = _wrong_route(state.route, position, meta, data)
    if missing is not None:
        return [Condition(Refusal.MISSING_INPUT, key, missing)]
    if off_grid(meta):
        text = f"{name} reads samples off the grid, and this loader's lie on one: use {_ITEMS}"
        return [Condition(Refusal.WRONG_SAMPLING, "data.dataset_type", text)]
    out: list[Condition] = []
    try:
        refuse_undeliverable(meta, params)
    except ValueError as exc:
        text = str(exc).removeprefix("classical_recon: ").rstrip(".")
        out.append(Condition(Refusal.MISSING_INPUT, key, f"{text}; {_ITEMS} states its arrays"))
    inputs = array_defects(data, meta) + axis_defects(data, meta)
    if not state.maps:
        inputs += map_defects(data, meta)
    out += [Condition(Refusal.MISSING_INPUT, k, text.rstrip(".")) for k, text in inputs]
    if state.route == SERIES:
        if not solves_volume(meta) and (reason := input_refusal(data, meta, params)):
            text = (
                f"{reason.rstrip('.')}; state data.quantitative.input_holds if the images hold it, "
                f"or serve them by {_ITEMS}"
            )
            out.append(Condition(Refusal.WRONG_PHASE, "data.quantitative.input_holds", text))
        return out
    if "mask" not in meta["required"] or mask_is_region(meta):
        return out
    # The data consistency of the network runs on the measured lines, filled k-space or not.
    if state.filled and position is not Position.DATA_CONSISTENCY:
        unfit = after_fill(meta)
        return out if unfit is None else [*out, unfit]
    found = sampling_defects(state.settings, meta, params, state.coils, f"{key}.params")
    return out + [Condition(Refusal.WRONG_SAMPLING, k, t.rstrip(".")) for k, t in found]


def _wrong_route(
    route: str, position: Position, meta: Mapping[str, Any], data: Any
) -> str | None:
    """Why nothing on this route reaches the seat, else ``None``."""
    if position in BEHIND_NETWORK:
        return (
            "this loader has neither a reference for the network's image nor the axes and arrays of "
            f"a solver behind it; an item of {_ITEMS} states them"
        )
    if route == SERIES and position is not Position.INPUT_FIT:
        return "it reads k-space and this loader serves images"
    if route == KSPACE and position is Position.INPUT_FIT:
        return (
            "this loader serves no parameter map to train on: use data.dataset_type: quantitative "
            "or solver_items"
        )
    if route == SERIES and not serves_images(meta, data):
        served = "magnitude images" if meta["input_domain"] == "coil_images" else "images"
        return f"it reads {meta['input_domain']} and this loader serves {served}"
    return None
