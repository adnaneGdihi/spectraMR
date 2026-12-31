"""The slice and the disease one item draws for its patient (``data.scanner_twin.patients_draw``),
handed to ``spectramr_io.patient_twin``. All data is SIMULATED."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import torch

from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_disease import (
    small_record,
    with_patient_options,
)
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library
from spectramr.data.plane.datasets._scanner_twin_ranges import choice, span
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["DrawnPatients", "drawn_patient", "require_patients"]


def drawn_patient(
    config: Any, patient_class: str, row: tuple[str, str, str | None], seed: int, patient_seed: int | None
) -> dict[str, Any]:  # fmt: skip
    """The values of this item's patient: ``slice_z_mm`` and what ``PatientSpec`` takes. A new
    field of the spec (a tissue spread) is added here. ``patient_seed`` is read by ``through_lesion``."""
    if (draw := config.patients_draw) is None:
        return {}
    _, pathology, stage = row
    gen = generator_from_seed(derived_seed(seed, "patient"))
    u_z, u_severity, u_hours, u_territory = torch.rand(4, generator=gen).tolist()
    out: dict[str, Any] = {}
    if draw.slice_z_mm is not None:
        out["slice_z_mm"] = span(draw.slice_z_mm, u_z)
    if draw.severity is not None and pathology != "healthy":
        out["severity"] = span(draw.severity, u_severity)
    if draw.hours is not None and pathology == "stroke" and stage == "acute":
        out["hours"] = span(draw.hours, u_hours)
    if draw.territory is not None and pathology == "stroke":
        out["territory"] = choice(draw.territory, u_territory)
    if draw.through_lesion and pathology != "healthy":
        if patient_seed is None:
            raise ValueError("through_lesion: the place of a lesion needs the seed of its patient")
        spec = _spec_of(config, patient_class, row, patient_seed, DrawnPatients(out))
        if (centre := small_record(spec).get("centre_mm")) is None:
            raise ValueError(f"through_lesion: {pathology} has no single lesion to cut through")
        out["slice_z_mm"] = float(centre[2]) + out.get("slice_z_mm", 0.0)
    return out


def _spec_of(config: Any, patient_class: str, row: Any, seed: int, patients: DrawnPatients) -> Any:
    spec = patients.PatientSpec(*row[:2], seed, stage=row[2])
    return with_patient_options(config, spec, patient_class)


class DrawnPatients:
    """``spectramr_io.patient_twin`` with the values of one item's patient."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.library = twin_library()[2]
        self.z_mm = values.get("slice_z_mm")
        self.values = {k: v for k, v in values.items() if k != "slice_z_mm"}

    def PatientSpec(self, *args: Any, **kwargs: Any) -> Any:  # noqa: N802 - the library's name
        return replace(self.library.PatientSpec(*args, **kwargs), **self.values)

    def render_patient(
        self, spec: Any, *, matrix: Any, fov_mm: Any, field_t: float, **kw: Any
    ) -> Any:
        if self.z_mm is None:
            return self.library.render_patient(
                spec, matrix=matrix, fov_mm=fov_mm, field_t=field_t, **kw
            )
        library = part("patients_draw.slice_z_mm", "patient_twin", ("render_slice",))
        return library.render_slice(
            spec, matrix, fov_mm, field_t, kw.get("oversample", 2), kw.get("device", "cpu"),
            op="patient_twin.render_patient", z_mm=self.z_mm,
        )  # fmt: skip


def require_patients(scanner: Any) -> None:
    """Render the ends of the drawn patient: the library owns its ranges and territories."""
    config = scanner.config
    if (draw := config.patients_draw) is None:
        return
    for patient_class, row in scanner.classes.items():
        anatomy, rendered = row[0], []
        for z, severity, hours, territory in itertools.product(
            draw.slice_z_mm or (None,), draw.severity or (None,), draw.hours or (None,),
            draw.territory or (None,),
        ):  # fmt: skip
            end = {
                "slice_z_mm": None if z is None else (z, z),
                "severity": None if severity is None else (severity, severity),
                "hours": None if hours is None else (hours, hours),
                "territory": None if territory is None else [territory],
            }
            at = config.model_copy(update={"patients_draw": draw.model_copy(update=end)})
            values: dict[str, Any] = {}
            try:
                values = drawn_patient(at, patient_class, row, 0, 0)
                if values in rendered:  # an end this class does not draw
                    continue
                rendered.append(values)
                patients = DrawnPatients(values)
                patients.render_patient(
                    _spec_of(config, patient_class, row, 0, patients), matrix=config.matrix, fov_mm=config.fov_mm[anatomy],
                    field_t=config.field_t,
                )  # fmt: skip
            except ValueError as exc:
                raise ValueError(
                    f"scanner_twin.patients_draw {values} cannot render {patient_class!r}: {exc}"
                ) from exc
