"""The field of a scanner's permanent magnet, and what the scanner adjusts on a patient before its scans.
All data is SIMULATED."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_grid import pair
from spectramr.config.schemas.data.scanner_twin_magnet import halbach_of
from spectramr.data.plane.datasets._scanner_twin_carried import carrying
from spectramr.data.plane.datasets._scanner_twin_coil_maps import positions
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["adjusted", "magnet_b0"]


def _heights(config: Any, offset_mm: float, layers: int) -> list[float]:
    """The place along z of each of ``layers`` layers of a slab, voxel ``n // 2`` at ``offset_mm``."""
    vol = config.volume
    return [offset_mm + (i - vol.partitions // 2) * vol.slice_mm for i in range(layers)]


def magnet_b0(config: Any, name: str, maps: Any, seed: int, kept: Any) -> Any:
    """Off-resonance in Hz of the magnet of the scanner ``name`` on the grid of ``maps``, one map per
    partition of a slab. ``seed`` is that of its coils: they are redrawn together. ``kept`` is a
    :class:`~._scanner_twin_coil_maps.CoilMaps`."""
    preset = config.scanners[name]
    row, field_t = preset.magnet, preset.field_t or config.field_t

    def make() -> Any:
        library = part("scanners.*.magnet", "halbach_magnet", ("HalbachMagnet", "halbach_b0"))
        magnet = halbach_of(row, derived_seed(seed, "magnet"))
        if config.volume is None:
            where = positions(config, maps, preset.offset_mm)
        else:
            heights = _heights(config, preset.offset_mm, config.volume.partitions)
            where = torch.stack([positions(config, maps, z) for z in heights], 1)
        return library.halbach_b0(
            where, magnet, field_t=field_t, b0_axis=preset.b0_axis, warmer_c=row.warmer_c
        )

    drawn = (seed, field_t, preset.offset_mm, preset.b0_axis, row.model_dump_json())
    return kept.take(("magnet", name, *drawn), maps, make)


def adjusted(
    config: Any, preset: Any, condition: Any, maps: Any, gen: torch.Generator,
    layers: list[Any] | None,
) -> Any:  # fmt: skip
    """``condition`` after the adjustments of ``preset.prescan`` on the patient ``maps``, or on all
    ``layers`` of a slab. ``gen`` draws their errors."""
    if preset.prescan is None:
        return condition
    library = part("scanners.*.prescan", "prescan", ("Prescan", "prescan"))
    seed = int(torch.randint(0, 2**62, (1,), generator=gen))
    spec = library.Prescan(**preset.prescan.model_dump(), seed=seed)
    offset = preset.offset_mm
    seen, z = (maps, offset) if layers is None else (layers, _heights(config, offset, len(layers)))
    # The shim sees the field of the tissue too, which the maps carry only from the first scan on.
    seen = carrying(seen, condition.carried)
    scanner = replace(condition.scanner, digitiser=condition.digitiser)
    scanner, _ = library.prescan(scanner, seen, pair(config.matrix), spec, z_mm=z)
    return condition._replace(
        scanner=replace(scanner, digitiser=condition.scanner.digitiser),
        digitiser=scanner.digitiser,
    )
