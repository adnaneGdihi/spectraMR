"""The image grid of ``data.scanner_twin``: ``matrix`` and ``fov_mm`` as ``(y, x)``, and what a grid
or field of view that is not square is not simulated with. ``y`` counts the rows."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import AfterValidator

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES, Anatomy
from spectramr.config.schemas.data.scanner_twin_labelled import GIVEN
from spectramr.config.schemas.data.scanner_twin_trajectories import is_noncartesian

__all__ = [
    "FieldOfView",
    "Matrix",
    "check_grid",
    "default_fields_of_view",
    "fov_of",
    "is_rectangular",
    "pair",
    "slice_of",
    "squared",
]

#: The item kinds whose scans take a ``(y, x)`` grid.
_ITEMS = ("scan", "session")


def pair(value: Any) -> tuple[Any, Any]:
    """``(y, x)`` of a number or a pair."""
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def squared(value: Any) -> Any:
    """A pair of two equal values as that value, so that a square grid has one spelling."""
    return value[0] if isinstance(value, tuple) and value[0] == value[1] else value


Matrix = Annotated[int | tuple[int, int], AfterValidator(squared)]
FieldOfView = Annotated[float | tuple[float, float], AfterValidator(squared)]


def fov_of(config: Any, anatomy: str) -> tuple[float, float]:
    return pair(config.fov_mm[anatomy])


def slice_of(config: Any, anatomy: str) -> float:
    """The thickness that the sequences of a scan of ``anatomy`` are written for, mm."""
    if name := _own_slices(config):
        return getattr(config, name).slice_mm
    return (config.slice_mm or {}).get(anatomy, ANATOMIES[anatomy].slice_mm)


def _own_slices(config: Any) -> str | None:
    """The name of the block that states the thickness of its slices, if there is one."""
    for item, name in (("volume", "volume"), ("series", "functional")):
        if config.item == item and getattr(config, name) is not None:
            return name
    return next((n for n in GIVEN if getattr(config, n) is not None), None)


def _check_slices(config: Any) -> None:
    if config.slice_mm is None:
        return
    if name := _own_slices(config):
        raise ValueError(f"scanner_twin.slice_mm is not read with {name}, which states its own")
    if any(not v > 0 for v in config.slice_mm.values()):
        raise ValueError(f"scanner_twin.slice_mm must be positive, got {config.slice_mm}")
    if unused := sorted(set(config.slice_mm) - {p.split("/")[0] for p in config.patients}):
        raise ValueError(f"scanner_twin.slice_mm names anatomies without patients: {unused}")


def is_rectangular(config: Any) -> bool:
    return isinstance(config.matrix, tuple) or any(
        isinstance(v, tuple) for v in config.fov_mm.values()
    )


def check_grid(config: Any) -> None:
    """Refuse a grid that is not even, and name what a rectangular one is not simulated with."""
    ny, nx = pair(config.matrix)
    if min(ny, nx) < 16 or ny % 2 or nx % 2:
        raise ValueError(f"scanner_twin.matrix must be even and at least 16, got {config.matrix}")
    if any(min(pair(v)) <= 0 for v in config.fov_mm.values()):
        raise ValueError(f"scanner_twin.fov_mm must be positive, got {config.fov_mm}")
    _check_slices(config)
    if not is_rectangular(config):
        return
    patients = [p.split("/") for p in config.patients]
    unread = {
        f"item: {config.item}": config.item not in _ITEMS,
        "measured patients": any(p[1:2] == ["measured"] for p in patients),
        "scanned patients": config.scan is not None,
        "labelled patients": config.labelled is not None,
        "measured heads": config.head is not None,
        "generators": bool(config.generators),
        "physiology": config.physiology is not None,
        "susceptibility": config.susceptibility or config.susceptibility_dephasing,
        "phase_encode_axis: -1": config.phase_encode_axis == -1,
        "protocols.*.matrix": any(p.matrix is not None for p in config.protocols.values()),
        "protocols.*.file": any(p.file is not None for p in config.protocols.values()),
        "protocols.*.family: radial or spiral": any(
            map(is_noncartesian, config.protocols.values())
        ),
        "scanners.*.artefacts": any(s.artefacts for s in config.scanners.values()),
    }
    if found := [name for name, on in unread.items() if on]:
        raise ValueError(
            "scanner_twin: a matrix or fov_mm that is not square is not simulated with "
            f"{', '.join(found)}"
        )


def default_fields_of_view() -> dict[Anatomy, float | tuple[float, float]]:
    """The field of view of every anatomy, mm."""
    return {name: row.fov_mm for name, row in ANATOMIES.items()}
