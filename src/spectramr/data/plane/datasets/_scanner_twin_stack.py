"""The ``stack`` item: a session of one slice beside the zero-filled contrasts of its neighbours.

The neighbours are the slices ``spectramr_io.patient_volume`` renders one slice thickness apart,
scanned with the same field errors, coils, sampled lines and intensity scale, each with its own
noise. All data is SIMULATED.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanned_patients import volunteer_slab
from spectramr.data.plane.datasets._scanner_twin_contrasts import acquire_all
from spectramr.data.plane.datasets._scanner_twin_dephasing import dephased
from spectramr.data.plane.datasets._scanner_twin_kinds import register_item_kind, session_item
from spectramr.data.plane.datasets._scanner_twin_neighbours import render_slab

__all__ = ["stack_item"]


@register_item_kind("stack")
def stack_item(
    scanner: Any, *, protocol: str, patient_class: str, preset: str, patient_seed: int,
    item_seed: int, coil_seed: int, volunteer: str | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The session item plus ``neighbor_contrasts`` ``[2 k N_c, H, W]``, slice by slice."""
    keys = {
        "protocol": protocol, "patient_class": patient_class, "preset": preset,
        "patient_seed": patient_seed, "item_seed": item_seed, "coil_seed": coil_seed,
        "volunteer": volunteer,
    }  # fmt: skip
    item = session_item(scanner, **keys)
    anatomy = scanner.classes[patient_class][0]
    k = scanner.config.neighbor_slices
    central = scanner.render(patient_class, patient_seed, volunteer, preset)
    grid = (2 * k + 1, central.slice_mm, central.field_t)
    slices = volunteer_slab(scanner, patient_class, patient_seed, volunteer, *grid)
    if slices is None:
        slices = render_slab(
            scanner, patient_class, patient_seed,
            slices=2 * k + 1, slice_mm=central.slice_mm, field_t=central.field_t,
        )  # fmt: skip
    slices = dephased(scanner.config, list(slices))  # one rate per tissue in all of them
    # The session's own draws again: the same field errors, coils and lines.
    gen, plays = scanner.plays(anatomy, protocol, preset, item_seed)
    condition = scanner.condition(gen, central, preset, anatomy, coil_seed)
    noise = generator_from_seed(item_seed)
    images = []
    for index, maps in enumerate(slices):
        if index == k:
            continue
        seeds = torch.randint(0, 2**62, (len(plays),), generator=noise).tolist()
        there = scanner.gas.beside(scanner.config, condition, central, maps)
        own = [(name, seed, lines) for (name, _, lines), seed in zip(plays, seeds, strict=True)]
        scans = acquire_all(scanner, anatomy, maps, there, own)
        images += [scan.combine(scan.measured) for scan in scans]
    return {**item, "neighbor_contrasts": torch.cat(images) / item["scale"]}
