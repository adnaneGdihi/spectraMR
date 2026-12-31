"""``data.scanner_twin.protocols`` whose readouts are spokes or spiral interleaves, not ky rows."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS

__all__ = [
    "NONCARTESIAN", "PLANAR", "check_trajectories", "full_spokes", "is_noncartesian", "readouts", "steps_ky",
]  # fmt: skip

#: The families whose samples a NUFFT grids.
NONCARTESIAN = ("radial", "spiral", *(name for name, row in FAMILY_ROWS.items() if row.off_grid))
#: The families of spokes, to whether every one starts at the centre.
_SPOKES: dict[str, Callable[[Any], bool]] = {"radial": lambda row: row.half_spokes} | {
    name: lambda row: True for name, row in FAMILY_ROWS.items() if row.off_grid == "spokes"
}
#: The families of which one excitation reads the whole plane.
PLANAR = ("echo_planar", "spin_echo_planar")


def is_noncartesian(row: Any) -> bool:
    """Whether the protocol ``row`` is of one of the ``NONCARTESIAN`` families."""
    return row.file is None and row.family in NONCARTESIAN


def steps_ky(row: Any) -> bool:
    """Whether the readouts of ``row`` are ky rows of the grid; not known here of a file."""
    return row.file is None and row.family not in NONCARTESIAN


def full_spokes(matrix: int, half: bool) -> int:
    """The spokes that lie one grid step apart at the edge of k-space; the library's default."""
    return math.ceil(math.pi * matrix / (1 if half else 2))


def readouts(row: Any, matrix: int) -> int:
    """The spokes or interleaves the protocol ``row`` plays on ``matrix``."""
    if (half := _SPOKES.get(row.family)) is not None:
        return int(row.spokes or full_spokes(matrix, half(row)))
    return int(row.interleaves)


def check_trajectories(config: Any) -> None:
    """Refuse a target with streaks, and an undersampling a trajectory does not read."""
    rows = {k: p for k, p in config.protocols.items() if is_noncartesian(p)}
    for name, row in rows.items():
        half = _SPOKES.get(row.family)
        need = full_spokes(config.matrix, half(row)) if half else 0
        if row.spokes is not None and row.spokes < need:
            raise ValueError(
                f"scanner_twin.protocols.{name}.spokes {row.spokes} leaves gaps in the target, which "
                f"needs {need} at matrix {config.matrix}: undersample the input with "
                "scanner_twin.scanners.*.acceleration"
            )
    if not rows:
        return
    named = f"protocols {sorted(rows)}, of which every acceleration-th readout is kept"
    alone = len(rows) == len(config.protocols)
    for name, scanner in config.scanners.items():
        key, fields = f"scanner_twin.scanners.{name}", type(scanner).model_fields
        if scanner.acceleration % 1 or (scanner.draw and scanner.draw.acceleration):
            raise ValueError(f"{key}.acceleration must be one whole number for {named}")
        if alone and scanner.center_fraction != fields["center_fraction"].default:
            raise ValueError(f"{key}.center_fraction is not read by {named}")
        step = scanner.acceleration
        if few := sorted(k for k, row in rows.items() if (row.interleaves or step) < step):
            raise ValueError(f"{key}.acceleration {step:g} leaves no interleave of {few}")
        if scanner.artefacts:
            raise ValueError(f"{key}.artefacts act on ky rows, which {sorted(rows)} do not read")
