"""The sequences of a scanner twin written before any scan, so that the audit reports one that cannot
be played: a flip angle, echo or repetition time the library refuses. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

from spectramr.data.plane.datasets._scanner_twin_dephasing import unmeasured_dephasing
from spectramr.data.plane.datasets._scanner_twin_drawable import slice_of, unplayable
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_limits import within_limits
from spectramr.data.plane.datasets._scanner_twin_patient_checks import require_patients_of
from spectramr.data.plane_spec.scanner_twin_velocity import velocity_encoding

__all__ = ["unplayable_protocols"]


def unplayable_protocols(data: Any) -> list[str]:
    """``protocol: reason`` for each protocol of ``data.scanner_twin`` that the library cannot write for
    an anatomy it is played on, at the matrix of the scan or of its target. Protocols that name a file
    are left to the run, which reads it. With them, what ``r2_prime`` cannot give a patient and what
    the options of a patient ask beyond the library."""
    import spectramr.data.plane.datasets.scanner_twin  # noqa: F401  registers the item kinds

    config = data.scanner_twin
    found = unmeasured_dephasing(config)
    try:
        require_patients_of(config)
    except ValueError as error:
        found.append(str(error))
    writer = TwinScanner.writer_of(config)
    if encoding := velocity_encoding(data):
        writer.encoding = encoding  # ty: ignore[missing-attribute]
    for name, row in config.protocols.items():
        if row.file is not None:
            continue
        for anatomy in (a for a, names in config.protocol_of.items() if name in names):
            slice_mm = slice_of(config, anatomy)
            if why := _why_not(writer, anatomy, name, slice_mm) or _beyond(
                writer, anatomy, name, slice_mm
            ):
                found.append(f"protocols.{name} on {anatomy}: {why}")
                break
    return found


def _beyond(writer: TwinScanner, anatomy: str, name: str, slice_mm: float) -> str | None:
    try:
        within_limits(writer, anatomy, name, slice_mm)
    except ValueError as error:
        return str(error)
    return None


def _why_not(writer: TwinScanner, anatomy: str, name: str, slice_mm: float) -> str | None:
    if type(writer).full_sequence is TwinScanner.full_sequence:
        sizes = dict.fromkeys((writer.acquired(name), writer.config.matrix))
        whys = (unplayable(writer, anatomy, name, slice_mm, n) for n in sizes)
        return next(filter(None, whys), None)
    try:  # a kind that plays a sequence of its own
        writer.full_sequence(anatomy, name, slice_mm)
    except ValueError as error:
        return str(error)
    return None
