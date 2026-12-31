"""``scanner_twin.growth_grid_mm``: disease drawn and grown on a fixed physical grid, then averaged
over the cells of the twin's object grid. The library owns the sampling (``growth_grid``) and the
heterogeneous fields (``heterogeneous_growth``)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from spectramr.core.native_extension import extension_submodule
from spectramr.core.saturation_scan import GROWTH, Growth

__all__ = [
    "crop_stack",
    "growth_grid",
    "heterogeneous_growth",
    "on_object_grid",
    "render_grid",
    "with_growth",
]


def heterogeneous_growth() -> Any:
    return extension_submodule(
        "a heterogeneous tumour growth needs a spectramr_io with heterogeneous_growth",
        "heterogeneous_growth",
        ("HeterogeneousGrowth", "grow_heterogeneous", "first_visible", "tissue_density"),
    )


def growth_grid() -> Any:
    return extension_submodule(
        "data.scanner_twin.growth_grid_mm needs a spectramr_io with growth_grid",
        "growth_grid",
        ("sample_maps", "cell_average", "grid_cells"),
    )


def with_growth(maps: Any, density: torch.Tensor, host: torch.Tensor) -> Any:
    """``maps`` holding the density their tumour was painted with and the ``host`` labels under it."""
    return replace(maps, record={**maps.record, GROWTH: Growth(density, host)})


def on_object_grid(maps: Any, matrix: int, oversample: int = 2, *, pools: bool = False) -> Any:
    """``maps`` of the growth grid on the object grid of a ``matrix`` scan. ``pools``: a label stands
    for exchanging pools, so a cell with protons takes that of its commonest tissue that has them."""
    grid, cells = growth_grid(), (matrix * oversample,) * 2
    out = grid.sample_maps(maps, cells, oversample=oversample)
    if not pools:
        return out
    signal = maps.pd > 0

    def commonest(labels: torch.Tensor) -> torch.Tensor:
        present = labels[signal].unique()
        share = [grid.cell_average(((labels == k) & signal).float(), cells) for k in present]
        return torch.where(out.pd > 0, present[torch.stack(share).argmax(0)], out.labels)

    out = replace(out, labels=commonest(maps.labels))
    if (growth := maps.record.get(GROWTH)) is None:
        return out
    return with_growth(out, grid.cell_average(growth.density, cells), commonest(growth.host))


def render_grid(matrix: int, fov_mm: float, grid_mm: float | None) -> dict[str, int]:
    """``render_patient`` arguments of the object grid, or of the growth grid of ``grid_mm``."""
    if grid_mm is None:
        return {"matrix": matrix}
    return {"matrix": growth_grid().grid_cells(fov_mm, grid_mm), "oversample": 1}


def crop_stack(maps: Any, rows: slice, cols: slice) -> Any:
    """The stack ``maps`` cut in plane to ``rows`` and ``cols``, its field of view with it."""
    cell = maps.fov_mm[0] / maps.pd.shape[-2]
    names = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
    cut = {n: getattr(maps, n)[:, rows, cols].clone() for n in names}
    ny, nx = cut["pd"].shape[-2:]
    return replace(maps, fov_mm=(ny * cell, nx * cell), **cut)
