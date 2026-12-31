"""The mice and rats of ``data.scanner_twin.rodent``. ``spectramr_io`` draws them. All is SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row
from spectramr.config.schemas.data.scanner_twin_rodent import RODENTS
from spectramr.core.ranges import between
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["is_rodent", "rodent_facts", "rodent_slices"]


def is_rodent(patient_class: str) -> bool:
    return class_row(patient_class)[0] in RODENTS


def rodent_slices(
    config: Any, patient_class: str, seed: int, *, field_t: float, device: Any, count: int = 1,
    slice_mm: float | None = None,
) -> list[Any]:  # fmt: skip
    """``count`` slices ``slice_mm`` apart of the animal of ``seed``, the middle one at its ``z_mm``."""
    library = part("rodent", "rodent", ("RodentSpec", "render_rodent"))
    anatomy, row = class_row(patient_class)[0], config.rodent
    species, region = RODENTS[anatomy]
    spec = library.RodentSpec(species=species, region=region, seed=seed, size_cv=row.size_cv)
    middle = between(row.z_mm, generator_from_seed(derived_seed(seed, "rodent_slice")))
    thick = slice_mm or ANATOMIES[anatomy].slice_mm
    return [
        library.render_rodent(
            spec, matrix=config.matrix, fov_mm=config.fov_mm[anatomy], field_t=field_t,
            slice_mm=thick, z_mm=middle + (i - count // 2) * thick, device=device,
        )
        for i in range(count)
    ]  # fmt: skip


def rodent_facts(row: Any) -> dict[str, Any]:
    """What provenance says of the animals of the block ``row``."""
    return {
        **row.model_dump(mode="json"),
        "values": "spectramr_io.rodent: shapes, trunk and the size of a rat are ASSUMPTIONS",
        "not_modelled": ["breathing", "heartbeat", "T2* of the tissue", "disease"],
    }
