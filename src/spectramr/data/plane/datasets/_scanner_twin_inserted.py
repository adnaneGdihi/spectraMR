"""Synthetic lesions of ``data.scanner_twin.inserted_lesions`` in the tissue maps of a patient, drawn
from the patient's seed. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_inserted import inserted_row
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_implants import with_implants
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_magnetic import with_magnetic_tissue
from spectramr.data.plane.datasets._scanner_twin_published import with_published_values
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["with_additions", "with_inserted_lesions"]


def with_additions(config: Any, patient_class: str, seed: int, maps: Any) -> Any:
    """``maps`` with all that the run puts into the tissue of the patient ``seed``."""
    maps = with_published_values(config, maps)
    maps = with_inserted_lesions(config, patient_class, seed, maps)
    return with_implants(config, patient_class, with_magnetic_tissue(config, patient_class, seed, maps))


def with_inserted_lesions(config: Any, patient_class: str, seed: int, maps: Any) -> Any:
    """``maps`` with the lesions of the class; the same maps where it has none or draws none."""
    row = inserted_row(config, patient_class)
    if row is None:
        return maps
    gen = generator_from_seed(derived_seed(seed, "inserted_lesions"))
    if float(torch.rand(1, generator=gen)) >= row.share:
        return maps
    names = ("insert_lesion", "irregular_mask", "random_site")
    library = part("inserted_lesions", "lesion_insert", names)
    tissue_mask = part("inserted_lesions", "tissue_ops", ("tissue_mask",)).tissue_mask
    low, high = row.count
    count = low + int(torch.randint(high - low + 1, (1,), generator=gen))
    # Where the lesions may lie is that of the patient without them: a second one may touch the first.
    inside = tissue_mask(maps, *row.within())
    masks = torch.zeros_like(inside)
    for _ in range(count):
        size = float(torch.rand(1, generator=gen))
        site, shape = torch.randint(0, 2**62, (2,), generator=gen).tolist()
        masks |= library.irregular_mask(
            maps, library.random_site(maps, site, *row.sites()),
            row.radius_mm[0] + size * (row.radius_mm[1] - row.radius_mm[0]),
            seed=shape, irregularity=row.irregularity,
        )  # fmt: skip
    return library.insert_lesion(maps, masks & inside, kind=row.kind, edge_mm=row.edge_mm)
