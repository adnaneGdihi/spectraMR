"""One ``solver_items`` item through the seats and the network between them.

The network refines one image or map: the output that the item's primary reference
(``data.solver_items.score[0]``) names, or ``network`` for the image in front of it. The refined tensor
takes that output's place, so the item is scored as without a network, and is returned as ``network``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.fp32_precision import autocast_off
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.solver_positions import BEFORE_NETWORK, Position
from spectramr.models.generators.classical_recon_inputs import sampled_bins
from spectramr.models.generators.classical_recon_items import COMBINED, main_output
from spectramr.models.generators.classical_recon_noncartesian import off_grid
from spectramr.models.generators.classical_recon_outputs import (
    combine_coils,
    returns_maps,
)

__all__ = ["NETWORK", "refine_item", "slot_reads"]

#: The name of the network's own output beside the solvers'.
NETWORK = "network"


def off_grid_data(arrays: Mapping[str, torch.Tensor]) -> bool:
    """The item's k-space is samples ``(..., C, M)`` on a trajectory."""
    return "trajectory" in arrays


def refine_item(
    model: Any,
    data: torch.Tensor,
    arrays: Mapping[str, torch.Tensor],
    image_shape: tuple[int, int] | None,
    refines: Any,
) -> dict[str, torch.Tensor]:
    """Every output by name for one item without a batch dim. ``refines`` is the item's primary
    reference. The seats behind the network are reported only, so a training step skips them."""
    if refines is None:
        raise ValueError("physics.solvers: the strategy names no reference to refine.")
    arrays = dict(arrays)
    measured = {"kspace": data, "arrays": dict(arrays), "maps": arrays.get("maps")}
    with torch.no_grad(), autocast_off(data):
        outputs, image = _before(model, data, arrays, image_shape)
        maps = arrays.get("maps")
        if maps is not None and maps.shape[-3] == data.shape[-2 if off_grid_data(arrays) else -3]:
            measured["maps"] = maps  # not those of virtual coils, which nobody measured
    name = refines.output
    value = outputs.get(name, image if name in (NETWORK, COMBINED) else None)
    if value is None:
        raise ValueError(f"physics.solvers: nothing in front of the network returns {name!r}.")
    part = value if refines.select is None else value.select(*refines.select)
    refined = _refine(model, part, measured)
    whole = refined
    if refines.select is not None:
        # The loss reads the refined component from ``whole``: the copy keeps its graph.
        whole = value.clone()
        whole.select(*refines.select).copy_(refined)
    outputs |= {NETWORK: refined, name: whole}
    if not model.training:
        with torch.no_grad(), autocast_off(data):
            outputs |= _after(model, whole.detach(), arrays, image_shape)
    return outputs


def _solve(
    solver: Any,
    data: torch.Tensor,
    arrays: Mapping[str, torch.Tensor],
    image_shape: tuple[int, int] | None,
) -> dict[str, torch.Tensor]:
    outputs = solver(data, solver_arrays=arrays, image_shape=image_shape)
    if not returns_maps(solver.meta):
        outputs.pop("valid", None)  # of the solver's own estimate, not of voxels
    return outputs


def _before(
    model: Any,
    data: torch.Tensor,
    arrays: dict[str, torch.Tensor],
    image_shape: tuple[int, int] | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """The outputs in front of the network and the image among them; ``arrays`` gains the found maps
    and, after a fill, the mask of the filled k-space."""
    outputs: dict[str, torch.Tensor] = {}
    image, last = None, None
    for position in BEFORE_NETWORK:
        solver = model.seat(position)
        if solver is None:
            continue
        found, last = _solve(solver, data, arrays, image_shape), position
        outputs |= found
        if position is Position.KSPACE_FILL:
            data = found[solver.meta["outputs"][0][0]]
            arrays["mask"] = sampled_bins(data)
        elif position is Position.COIL_MAPS:
            arrays["maps"], data = found["maps"], found.get("kspace", data)
        if not returns_maps(solver.meta):
            image = found[main_output(solver.meta)]
    if last is Position.COIL_MAPS or (image is None and last is None):
        image = _image_of(model, data, arrays, found=last is not None)
    if last is Position.COIL_MAPS and image is not None:
        # The combination by the found maps, which the network and every later seat use.
        outputs[COMBINED] = image
    return outputs, image


def _image_of(
    model: Any, data: torch.Tensor, arrays: Mapping[str, torch.Tensor], *, found: bool
) -> torch.Tensor:
    """The network's input when no solver returns one: the data, or their coils combined."""
    domain = "kspace" if found else model.domain
    if domain == "image":
        return data
    if off_grid_data(arrays):
        raise ValueError(
            "physics.solvers: samples off the grid need an initial_recon in front of the network."
        )
    coils = data if domain == "coil_images" else ifft2c(data.to(torch.complex64))
    maps = arrays.get("maps")
    return combine_coils(coils, None if maps is None else maps.to(torch.complex64))


def _after(
    model: Any,
    image: torch.Tensor,
    arrays: Mapping[str, torch.Tensor],
    image_shape: tuple[int, int] | None,
) -> dict[str, torch.Tensor]:
    """The outputs of the solvers behind the network, each fed by the one before it."""
    outputs: dict[str, torch.Tensor] = {}
    step = model.seat(Position.IMAGE_STEP)
    if step is not None:
        outputs |= _solve(step, image, arrays, image_shape)
        image = outputs[main_output(step.meta)]
    fit = model.seat(Position.OUTPUT_FIT)
    if fit is not None:
        outputs |= _solve(fit, image, arrays, image_shape)
    return outputs


def _refine(model: Any, value: torch.Tensor, measured: Mapping[str, Any]) -> torch.Tensor:
    """The network on ``value (..., H, W)``: its last leading axis as channels when the network has
    as many, else every leading axis as the batch; 0 where ``value`` holds no number."""
    if value.ndim < 2:
        raise ValueError(f"physics.solvers: a network takes a plane, not {tuple(value.shape)}.")
    parts = 2 if value.is_complex() else 1
    planes = torch.view_as_real(value).movedim(-1, -3) if parts == 2 else value.unsqueeze(-3)
    planes = planes.float().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    lead, size = tuple(value.shape[:-2]), value.shape[-2:]
    channels = model.in_channels
    fits = {parts, parts * (lead[-1] if lead else 1), parts * math.prod(lead)}
    if channels not in fits:
        kind = "complex" if parts == 2 else "real"
        raise ValueError(
            f"physics.solvers: the network takes {channels} channels and is handed {kind} planes "
            f"{tuple(value.shape)}: model.in_channels is one of {sorted(fits)}."
        )
    batch = planes.reshape(-1, channels, *size)
    context = _measurement(model, measured, len(batch), lead, size)
    refined = model.network(batch, **model.network_kwargs(**context))
    if refined.shape != batch.shape:
        raise ValueError(
            f"physics.solvers: the network turned {tuple(batch.shape)} into {tuple(refined.shape)}; "
            "on solver_items it returns the shape it takes."
        )
    refined = refined.float().reshape(*lead, parts, *size)
    if parts == 1:
        return refined[..., 0, :, :]
    return torch.view_as_complex(refined.movedim(-3, -1).contiguous())


def _measurement(
    model: Any,
    measured: Mapping[str, Any],
    items: int,
    lead: tuple[int, ...],
    size: tuple[int, ...],
) -> dict[str, Any]:
    """What the network's data consistency reads: the measured k-space and its mask, never the
    filled ones, and the maps in use."""
    if model.domain != "kspace":
        return {}
    kspace, arrays = measured["kspace"].to(torch.complex64), dict(measured["arrays"])
    maps = measured["maps"]
    maps = None if maps is None else maps.to(torch.complex64)
    slot = model.slot
    if slot is None:
        if off_grid_data(arrays) or "mask" not in arrays:
            return {}
        kspace, mask = kspace.reshape(-1, *kspace.shape[-3:]), arrays["mask"]
        mask = mask.reshape(-1, 1, *mask.shape[-2:])
    else:
        slot.bind(kspace, maps, arrays, lead)
        # The slot checks coils and shapes; the solver reads what was bound.
        coils = kspace.shape[-2] if slot.off_grid else kspace.shape[-3]
        kspace = kspace.new_zeros(()).expand(items, coils, *size)
        mask = kspace.real.new_ones(()).expand(items, 1, *size)
    if maps is not None:
        maps = maps.reshape(-1, *maps.shape[-3:]).expand(items, -1, -1, -1)
    return {"kspace_measured": kspace, "mask": mask, "sensitivity_maps": maps}


def slot_reads(meta: Mapping[str, Any]) -> frozenset[str]:
    """The arrays beside k-space, mask and maps that a method in the slot is handed."""
    return frozenset(meta["arrays"]) | ({"weights"} if off_grid(meta) else frozenset())
