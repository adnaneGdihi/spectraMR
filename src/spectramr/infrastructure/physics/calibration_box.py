"""Geometry of the centred k-space box the coil-map estimators calibrate from.

``acs_size`` alone gives a square. Cartesian masks keep whole readout lines, so the box
may be taller than the few phase-encode columns every rung keeps: ``acs_rows`` (dim -2)
by ``acs_size`` (dim -1).
"""

from __future__ import annotations

import torch

__all__ = ["core_extent", "core_rows", "rows_defect", "window_to_box"]


def _start(n: int, size: int) -> int:
    return n // 2 - size // 2


def _largest_centred_square(core: torch.Tensor) -> int:
    """Side of the largest centred square, centred as the ACS block is, inside ``core``."""
    h, w = core.shape
    for side in range(min(h, w), 0, -1):
        h0, w0 = _start(h, side), _start(w, side)
        if bool(core[h0 : h0 + side, w0 : w0 + side].all()):
            return side
    return 0


def core_extent(core: torch.Tensor) -> tuple[int, int, int]:
    """``(height, width, side)`` of the bool ``core``: side of its largest centred square."""
    h, w = core.shape
    return int(h), int(w), _largest_centred_square(core)


def core_rows(core: torch.Tensor, side: int) -> int:
    """Rows of the tallest centred box of ``side`` columns inside the bool ``core``."""
    h, w = core.shape
    if side < 1:
        return 0
    w0 = _start(w, side)
    kept = core[:, w0 : w0 + side].all(dim=1).tolist()
    return next((r for r in range(h, 0, -1) if all(kept[_start(h, r) : _start(h, r) + r])), 0)


def rows_defect(rows: int | None, height: int, kept: int) -> str | None:
    """Why a box of ``rows`` rows leaves a core that keeps ``kept`` of ``height``, or None."""
    if rows is None or min(rows, height) <= kept:
        return None
    return (
        f"physics.coil_processing.estimation.acs_rows={rows} reaches outside the mask "
        f"ladder's guaranteed core, which keeps {kept} centred rows of {height} at every "
        f"rung. Set acs_rows <= {kept}."
    )


def window_to_box(kspace: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """``kspace`` ``(..., H, W)`` zeroed outside the centred ``rows`` x ``cols`` box."""
    h, w = kspace.shape[-2:]
    r, c = min(rows, h), min(cols, w)
    box = (..., slice(_start(h, r), _start(h, r) + r), slice(_start(w, c), _start(w, c) + c))
    out = torch.zeros_like(kspace)
    out[box] = kspace[box]
    return out
