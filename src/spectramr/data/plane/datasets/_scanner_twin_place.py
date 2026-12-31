"""Where the head lies in the image: ``scanners.*.head_offset_mm``. All data is SIMULATED."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import torch

from spectramr.data.rep_mask_patterns import seeded_generator

__all__ = ["placed"]


def _cells(maps: Any, ranges: dict[str, tuple[float, float]], noise: int) -> list[int]:
    """The offset along y and x, in whole cells of the object grid."""
    share = torch.rand(2, generator=seeded_generator("scanner_twin_head", noise)).tolist()
    shape, out = maps.pd.shape[-2:], []
    for axis, u in enumerate(share):
        low, high = ranges.get("yx"[axis], (0.0, 0.0))
        out.append(round((low + (high - low) * u) * shape[axis] / maps.fov_mm[axis]))
    return out


def _require_room(maps: Any, cells: list[int]) -> None:
    """Refuse an offset that would push tissue out at one edge and in at the other."""
    head = maps.pd > 0
    for name, shift, over in zip("yx", cells, (head.any(-1), head.any(-2)), strict=True):
        lost = over[-shift:] if shift > 0 else over[:-shift]
        if shift and lost.any():
            raise ValueError(
                f"scanner_twin.scanners.*.head_offset_mm.{name}: an offset of {shift} of "
                f"{len(over)} cells moves the head out of fov_mm {maps.fov_mm}: narrow the range"
            )


def placed(preset: Any, maps: Any, noise: int) -> Any:
    """``maps`` of the head at the place the scan with the noise seed ``noise`` draws. Every map of
    the tissue moves, the lesion's with them; coils and magnet do not. The same object without the
    option. Whole cells, so no value is interpolated."""
    if preset.head_offset_mm is None:
        return maps
    cells = _cells(maps, preset.head_offset_mm, noise)
    _require_room(maps, cells)
    moved = {
        f.name: value.roll(cells, dims=(-2, -1))
        for f in fields(maps)
        if isinstance(value := getattr(maps, f.name), torch.Tensor)
    }
    return replace(maps, **moved)
