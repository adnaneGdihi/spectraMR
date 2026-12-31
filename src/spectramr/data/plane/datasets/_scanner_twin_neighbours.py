"""The contiguous slices of one patient, for the items that image or show more than one. All data is
SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.data.plane.datasets._scanner_twin_disease import with_patient_options
from spectramr.data.plane.datasets._scanner_twin_inserted import with_additions
from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["render_slab"]


def render_slab(
    scanner: Any, patient_class: str, seed: int, *, slices: int, slice_mm: float, field_t: float
) -> list[Any]:
    """The tissue maps of ``slices`` contiguous slices of an analytic patient of ``scanner``."""
    layers = scanner.lesions.slices(scanner, patient_class, seed, field_t, slices, slice_mm)
    if layers is None:
        anatomy, pathology, stage = scanner.classes[patient_class]
        volumes = part("item", "patient_volume", ("render_volume",))
        patients = part("item", "patient_twin", ("PatientSpec",))
        spec = patients.PatientSpec(anatomy, pathology, seed, stage=stage)
        spec = with_patient_options(scanner.config, spec, patient_class)
        layers = volumes.render_volume(
            spec, matrix=scanner.config.matrix, fov_mm=scanner.config.fov_mm[anatomy],
            slices=slices, slice_mm=slice_mm, field_t=field_t, device=scanner.device,
        )  # fmt: skip
    return with_additions(scanner.config, patient_class, seed, list(layers))
