"""Scans whose lines are columns of the stored k-space, fitted as if they were rows.

The sequences read along x and encode y. For the other scans x and y are exchanged before the fit
(``data.plane.datasets._scanner_twin_lines`` does so for the simulator), and :func:`in_file_axes` names
what was found by the axes of the file again.
"""

from __future__ import annotations

import torch

from spectramr.config.schemas.data.scanner_twin_lines import COLUMNS, ROWS
from spectramr.infrastructure.physics.scan_fit import Estimate

__all__ = ["COLUMNS", "ROWS", "as_rows", "exchanged", "in_file_axes", "line_fits", "lines_along"]

_AXIS = {"x": "y", "y": "x"}
#: Terms that change sign when x and y are exchanged.
_MIRRORED = ("x2-y2", "turn")


def line_fits(mask: torch.Tensor) -> dict[int, bool]:
    """Whether ``mask`` ``[H, W]`` holds whole rows, and whole columns; both where all is measured."""
    held = mask > 0
    return {ROWS: bool((held == held[:, :1]).all()), COLUMNS: bool((held == held[:1]).all())}


def lines_along(mask: torch.Tensor, stated: float | None) -> int:
    """The axis along which the measured lines of ``mask`` ``[H, W]`` step: what is ``stated``, else what
    the mask shows."""
    fits = line_fits(mask)
    if stated is not None:
        if not fits[int(stated)]:
            raise ValueError(f"a line is measured in part for phase_encode_axis {int(stated)}")
        return int(stated)
    if all(fits.values()):
        raise ValueError(
            "every sample is measured, so the mask does not show whether the lines are rows or columns: "
            f"state phase_encode_axis ({ROWS}: rows, {COLUMNS}: columns) on the contrast"
        )
    if not any(fits.values()):
        raise ValueError("a line is measured in part; whole rows or whole columns are needed")
    return ROWS if fits[ROWS] else COLUMNS


def as_rows(value: torch.Tensor, lines: int) -> torch.Tensor:
    """``value`` with y and x exchanged where the lines are columns; twice, it is the same."""
    return value.mT if lines == COLUMNS else value


def exchanged(names: tuple[str, ...]) -> tuple[list[int], list[float], tuple[str, ...]]:
    """``(from, sign, names)``: where each term comes from, its sign and its name when x and y are exchanged."""
    renamed = tuple(_AXIS.get(n, n) for n in names)
    order = names if set(renamed) == set(names) else renamed
    sign = [-1.0 if n in _MIRRORED else 1.0 for n in order]
    return [renamed.index(n) for n in order], sign, order


def in_file_axes(one: Estimate) -> Estimate:
    """An estimate of a scan with exchanged axes, by the names of the axes in the file."""
    at, sign, order = exchanged(one.names)
    return Estimate(
        one.value[:, at] * one.value.new_tensor(sign), one.error[:, at], one.told[:, at],
        tuple(one.units[i] for i in at), order,
    )  # fmt: skip
