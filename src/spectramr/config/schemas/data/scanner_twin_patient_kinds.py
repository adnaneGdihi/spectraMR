"""The rows of ``scanner_twin_kinds.ITEM_OPTIONS`` about who is scanned: patients, their diseases and what
is put into them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectramr.config.schemas.data.scanner_twin_option_rows import field

__all__ = ["PATIENT_ROWS"]

Used = Callable[[Any], list[str]]


def _entries(of: Callable[[Any], Any], where: str) -> Used:
    return lambda c: [f"scanner_twin.{where}.{name}" for name in of(c)]


#: Option to the item kinds that read it and the YAML paths that turn it on.
PATIENT_ROWS: dict[str, tuple[str, Used]] = {
    "labelled": ("scan session stack volume", field("labelled")),
    "head": ("scan session", field("head")),
    "inserted_lesions": (
        "scan session",
        _entries(lambda c: c.inserted_lesions, "inserted_lesions"),
    ),
    # No exchange value of blood or of a deep nucleus is known for a saturation.
    "magnetic_tissue": (
        "scan session stack volume phase_contrast series",
        field("magnetic_tissue"),
    ),
    # A bleed is drawn in the slice of the item; brain/haemorrhage has one that is a body.
    "bleeds": (
        "scan session",
        _entries(lambda c: getattr(c.magnetic_tissue, "bleeds", ()), "magnetic_tissue.bleeds"),
    ),
    "implants": ("scan session stack volume", _entries(lambda c: c.implants, "implants")),
    "published_values": ("scan session stack volume cine", field("published_values")),
    # A b tensor is that of one slice's sequence.
    "fibres": ("scan session stack", field("fibres")),
    "patients_draw": ("scan session", field("patients_draw")),
    "tissue_cv": (
        "scan session course stack volume saturation cine tracer quantity",
        lambda c: ["scanner_twin.tissue_cv"] if c.tissue_cv is not None else [],
    ),
    "head_height_cv": ("scan session stack volume tracer", field("head_height_cv")),
    "patient_options": (
        "scan session course stack volume series saturation cine tracer",
        field("patient_options"),
    ),
    "connected_body": ("scan session stack volume", field("connected_body")),
    "several_diseases": (
        "scan session course stack volume saturation tracer quantity",
        lambda c: [f"scanner_twin.patients {p}" for p in c.patients if "+" in p],
    ),
}
