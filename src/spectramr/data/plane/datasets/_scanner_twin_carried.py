"""``data.scanner_twin.patient_field``: the off-resonance that the patient makes, held by its tissue maps
so that every scan takes it along when the patient moves. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

from spectramr.config.schemas.data.scanner_twin_patient_field import tissue_moves
from spectramr.data.plane.datasets._scanner_twin_library import part, with_fields

__all__ = ["b0_direction", "breath_field", "carrying", "tissue_and_shim", "total_b0", "wanted", "without_b0"]

_KNOB = "patient_field"
_REST = (0.0, 0.0)


#: Unit vectors in the image; along ``z`` it is the anatomy that says how the slice lies in the magnet.
_ACROSS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0)}


def b0_direction(scanner: Any) -> tuple[float, float, float] | None:
    """The static field in a magnet whose field lies in the image; None: that of the anatomy."""
    return _ACROSS.get(scanner.b0_axis)


def tissue_and_shim(
    spec: Any, shim: int, phase: tuple[float, float] = _REST,
    shim_phase: tuple[float, float] | None = _REST, **grid: Any,
) -> Any:  # fmt: skip
    """The parts of the field of ``spec`` in ``phase`` that the tissue and the shim make. The shim is that
    of the patient at rest: a scanner is shimmed once; ``shim_phase`` None is ``phase``. ``slices`` in ``grid`` asks for a slab."""
    name = "volume_b0" if "slices" in grid else "patient_b0"
    make = getattr(part(_KNOB, "patient_susceptibility", (name,)), name)
    return make(spec, shim=shim, phase=phase, shim_phase=shim_phase, parts=True, **grid)


def carrying(maps: Any, b0_hz: Any) -> Any:
    """``maps``, one slice's or a list of a slab's, whose tissue makes ``b0_hz``; None: as they are."""
    if b0_hz is None:
        return maps
    out = part(_KNOB, "patient_field", ("carry_b0",)).carry_b0(maps, b0_hz)
    return list(out) if isinstance(maps, list) else out


def breath_field(
    config: Any, spec: Any, grid: dict[str, Any], b0: tuple[float, float, float] | None = None
) -> Callable[[Any, Any], Any]:
    """``give(moved, phase)``: ``moved``, the patient ``spec`` in ``phase``, with the field that the tissue
    makes there in the static field along ``b0``, by default the anatomy's. A beat moves no gas and no lung, so the phases of one breath share a field."""
    if not tissue_moves(config):
        return lambda moved, phase: moved

    @cache
    def tissue(breath: float) -> Any:
        # Only the tissue is kept, so the patient is not rendered at rest for the shim.
        return tissue_and_shim(
            spec, config.susceptibility_shim, (breath, 0.0), shim_phase=None, b0=b0, **grid
        )[0]

    return lambda moved, phase: carrying(moved, tissue(phase[0]))


def without_b0(maps: Any) -> Any:
    """``maps`` whose tissue makes no field, as an ideal scanner or a corrected target sees them."""
    if isinstance(maps, list):
        return [without_b0(m) for m in maps]
    if getattr(maps, "b0_hz", None) is None:
        return maps
    return with_fields(maps, b0_hz=None)


def wanted(maps: Any, condition: Any) -> tuple[Any, Any]:
    """The maps and the scanner of the target scan."""
    if condition.target is None:
        return maps, condition.scanner
    return without_b0(maps), condition.target


def total_b0(condition: Any) -> Any:
    """The off-resonance of the scanner and of the patient where it lay for the shim."""
    if condition.carried is None:
        return condition.scanner.b0_hz
    return condition.scanner.b0_hz + condition.carried
