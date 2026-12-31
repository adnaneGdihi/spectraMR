"""``classical_recon`` on the ``solver_items`` route: the solve of one item.

An item's record names its arrays as the solver's row does, so each is handed over by name.
Whether a method fits an item is :mod:`~spectramr.models.generators.classical_recon_item_checks`'s.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import pairwise
from typing import Any

import torch

from spectramr.models.generators.classical_recon_noncartesian import off_grid
from spectramr.models.generators.classical_recon_outputs import (
    COIL_RESOLVED,
    one_image,
    returns_maps,
)
from spectramr.models.generators.classical_recon_thermometry import post_solve_arrays

__all__ = [
    "CALL_INPUTS",
    "COMBINED",
    "OPTIONS",
    "arrays_read",
    "main_output",
    "refuse_lattice",
    "refuse_options",
    "signal_statement",
    "solve_item",
]

#: What ``solve`` takes by name beside a method's own arrays.
CALL_INPUTS = ("mask", "maps", "weights", "x_init", "x_ref")
#: The model options that speak for the arrays or the signal of the other routes.
OPTIONS = (
    "temporal_basis",
    "joint_images",
    "phase_rad_per_ppm",
    "magnitude_weights",
    "density_weights",
    "nonnegative_signal",
)
#: The name of a coil-resolved result's combined image.
COMBINED = "combined_image"


def main_output(meta: Mapping[str, Any]) -> str:
    """The name of a reconstruction's image on this route."""
    return COMBINED if meta["output_domain"] in COIL_RESOLVED else str(meta["outputs"][0][0])


def refuse_lattice(metas: Iterable[Mapping[str, Any]], mask: torch.Tensor) -> None:
    """Raise on every R-th line, beside a centre block, for a method built for incoherent samples:
    its aliases are copies of the object, which no sparsity tells from it."""
    names = [meta["name"] for meta in metas if meta["sampling"] == "incoherent"]
    if not names:
        return
    plane = (mask != 0).reshape(-1, *mask.shape[-2:])[0].cpu()
    for lines, axis in ((plane, "columns"), (plane.T, "rows")):
        if not bool((lines == lines[:1]).all()):
            continue
        on = lines[0].nonzero().flatten().tolist()
        gaps = [b - a for a, b in pairwise(on) if b - a > 1]
        # The steps into the centre block and out of it are not the lattice's.
        if len(gaps) > 3 and sum(gap != max(gaps) for gap in gaps) <= 2:
            raise ValueError(
                f"solver_items: {', '.join(names)} needs incoherent sampling, and this item's mask "
                f"takes every {max(gaps)}-th of its {axis}."
            )


def arrays_read(meta: Mapping[str, Any]) -> tuple[str, ...]:
    """Every array the method can be handed."""
    inputs = {*meta["required"], *meta["optional"]}
    return (*(n for n in CALL_INPUTS if n in inputs), *meta["arrays"])


def refuse_options(meta: Mapping[str, Any], **options: Any) -> None:
    """Raise on a model option another route owns: an item states its arrays itself."""
    if stated := sorted(k for k, v in options.items() if v):
        raise ValueError(
            f"classical_recon: {meta['name']!r} reads its arrays from the items of data."
            f"dataset_type: solver_items; remove model.model_kwargs {stated}."
        )


def signal_statement(meta: Mapping[str, Any], nonnegative: bool) -> bool:
    """``nonnegative_signal``, refused on a method for which it says nothing."""
    if nonnegative and meta["needs_phase"] != "sign":
        raise ValueError(
            f"classical_recon: nonnegative_signal speaks for the sign of the images; {meta['name']!r} "
            f"needs {meta['needs_phase']!r} of their phase. Remove it."
        )
    return bool(nonnegative)


def _handed(value: torch.Tensor, spec: Mapping[str, Any]) -> torch.Tensor:
    # The library takes every tensor on one device and itself reads an ``on_host`` array there.
    return value.to(torch.complex64) if spec["dtype"] == "complex64" else value


def solve_item(
    model: Any,
    data: torch.Tensor,
    arrays: Mapping[str, torch.Tensor],
    image_shape: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """The outputs of ``model``'s method for one item, by name, in the order its record states.

    An image is scored where the coil maps measure something, as on the other routes; a coil-resolved
    result also comes as ``combined_image``, by the item's coil maps when it has them for these coils,
    else by root sum of squares.
    """
    meta = model.meta
    given = {n: arrays[n] for n in arrays_read(meta) if n in arrays}
    inputs: dict[str, Any] = {n: given[n] for n in CALL_INPUTS if n in given}
    for image in ("x_init", "x_ref"):
        if image in inputs:
            inputs[image] = inputs[image].to(torch.complex64)
    own = {n: _handed(given[n], spec) for n, spec in meta["arrays"].items() if n in given}
    own |= {n: arrays[n] for n in post_solve_arrays(model.drift_order) if n in arrays}
    if image_shape is not None:
        inputs["image_shape"] = image_shape
    # An axis the data lack is a set axis: the maps of each slice of a multi-slice plane.
    items = data.ndim - (2 if off_grid(meta) else 3)
    if "maps" in inputs and inputs["maps"].ndim - 3 > items:
        inputs["map_sets"] = True
    result = model.reconstruct(data.to(torch.complex64), arrays=own or None, **inputs)
    outputs = dict(result.outputs)
    if returns_maps(meta):
        return outputs
    maps = arrays.get("maps")
    image = one_image(meta, outputs, None if maps is None else maps.to(torch.complex64))
    return {**outputs, main_output(meta): image}
