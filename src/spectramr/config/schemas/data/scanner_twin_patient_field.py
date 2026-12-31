"""``data.scanner_twin.patient_field``: which part of the off-resonance the patient makes and takes along
when it moves."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from spectramr.config.schemas.data.scanner_twin_options import LATE

__all__ = ["PatientField", "check_patient_field", "moving_field", "series_field", "tissue_moves"]

PatientField = Annotated[
    Literal["off", "tissue"] | None,
    Field(
        description="tissue: the B0 that the patient makes moves with it. Unset: off, but a series moves the "
        "whole map with the head; docs/scanner_twin.rst.",
        json_schema_extra=LATE,
    ),
]


def tissue_moves(config: Any) -> bool:
    """Whether the field of the tissue and gas goes with the patient, without that of the shim."""
    return config.patient_field == "tissue"


def series_field(config: Any) -> str:
    """The library's ``field`` for ``item: series``, whose head takes the whole map along if unset."""
    return "head" if config.patient_field is None else "scanner"


def moving_field(config: Any) -> list[str]:
    """The key where it moves a field, for the kinds of item that serve it."""
    return ["scanner_twin.patient_field: tissue"] if tissue_moves(config) else []


def check_patient_field(config: Any) -> None:
    """Refuse a value that moves nothing."""
    if tissue_moves(config) and not config.susceptibility:
        raise ValueError("scanner_twin.patient_field: tissue needs susceptibility: true")
