"""Scans of ``data.scanner_twin.quantity`` whose signal is a property of the still tissue: sodium, T1rho and
the fluorine of labelled cells. SIMULATED; the library holds the values and their sources."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.quantity_scan import Shot, Taken, drawn, library, pixels, quantity, site
from spectramr.core.seeding import generator_from_seed

__all__ = ["fluorine", "sodium", "t1rho"]


def _by_label(maps: Any, values: dict[str, float], other: Any) -> Any:
    """``[h, w]``: the number of each cell's label, ``other`` where it has none."""
    out = other.expand(maps.pd.shape)
    for i, name in enumerate(maps.label_names):
        if name in values:
            out = torch.where(maps.labels == i, values[name], out)
    return torch.where(maps.pd > 0, out, 0.0)


@quantity("sodium", nucleus="SODIUM")
def sodium(shot: Shot) -> Taken:
    lib = library("sodium", "acquire_sodium", "sodium_pools")
    given = drawn(shot.scan.concentrations, generator_from_seed(shot.seed))
    played = lib.acquire_sodium(
        shot.play, shot.sequence, shot.maps, shot.scanner, noise_seed=shot.noise_seed,
        concentrations=given,
    )  # fmt: skip
    held = lib.sodium_pools(shot.maps, concentrations=given)[0].record["sodium"]
    zero = shot.maps.pd.new_zeros(())
    truth = _by_label(shot.maps, {name: row["mm"] for name, row in held.items()}, zero)
    kspace = shot.filled(played.signal, played.k)[None]
    return Taken(kspace, {"sodium_mm": pixels(shot.maps, truth)[None]}, (0.0,), {"mm": given})


@quantity("t1rho")
def t1rho(shot: Shot) -> Taken:
    lib, scan = library("t1rho", "SpinLock", "locked"), shot.scan
    seeds = library("scan_seeds", "scan_seed").scan_seed
    given = drawn(scan.t1rho_ms, generator_from_seed(shot.seed))
    held: dict[str, float] = {}

    def run(sequence: Any, maps: Any, scanner: Any, **options: Any) -> Any:
        rows = maps.record["t1rho"]["tissues"]
        held.update({name: row["ms"] for name, row in rows.items() if "ms" in row})
        return shot.play(sequence, maps, scanner, **options)

    images = []
    for i, ms in enumerate(scan.lock_ms):
        played = lib.locked(
            run, shot.sequence, shot.maps, shot.scanner, lib.SpinLock(ms, scan.lock_hz, scan.lock),
            noise_seed=seeds(shot.noise_seed, "quantity.t1rho", i), t1rho_ms=given,
        )  # fmt: skip
        images.append(shot.filled(played.signal, played.k))
    # Fluid and what gives no signal have the T2 of the maps, as the library takes them.
    truth = pixels(shot.maps, _by_label(shot.maps, held, shot.maps.t2_ms))[None]
    return Taken(torch.stack(images), {"t1rho_ms": truth}, scan.lock_ms, {"ms": given})


@quantity("fluorine", nucleus="FLUORINE")
def fluorine(shot: Shot) -> Taken:
    lib = library("fluorine", "CellDepot", "ReferenceTube", "acquire_fluorine")
    scan, maps, gen = shot.scan, shot.maps, generator_from_seed(shot.seed)
    row, depots = scan.depots, []
    low, high = row.count
    for _ in range(int(torch.randint(low, high + 1, (1,), generator=gen))):
        own = {name: getattr(row, name) for name in ("radius_mm", "cells_per_ml", "hours")}
        x, y, _ = site(maps, gen, row.tissues)
        depots.append(
            lib.CellDepot(centre_mm=(x, y), spins_per_cell=row.spins_per_cell, **drawn(own, gen))
        )
    corner = [-(0.5 * fov - 1.25 * scan.tube_radius_mm) for fov in maps.fov_mm]
    tube = lib.ReferenceTube(
        scan.tube_mm or (corner[1], corner[0]), scan.tube_radius_mm, scan.tube_fluorine_mm
    )
    out = lib.acquire_fluorine(
        shot.sequence, maps, shot.scanner, depots, tube, matrix=shot.matrix,
        noise_seed=shot.noise_seed, t1_ms=scan.t1_ms, t2_ms=scan.t2_ms,
    )  # fmt: skip
    facts = {"cells": out.cells, "depots": out.record["depots"], "tube": out.record["tube"]}
    return Taken(out.kspace[None], {"fluorine_mm": out.fluorine_mm[None]}, (0.0,), facts)
