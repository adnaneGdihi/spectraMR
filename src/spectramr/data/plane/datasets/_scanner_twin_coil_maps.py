"""The receive maps of a scanner on the grid of the object, by the kind of its coils. All data is
SIMULATED."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from spectramr.config.schemas.data.scanner_twin_coils import coil_count
from spectramr.config.schemas.data.scanner_twin_dielectric import dielectric_fields
from spectramr.config.schemas.data.scanner_twin_grid import fov_of, pair
from spectramr.core.dispatch_snapshot import sha256_file
from spectramr.data.plane.datasets._scanner_twin_coil_pose import posed
from spectramr.data.plane.datasets._scanner_twin_library import part, twin_library

__all__ = ["COIL_KINDS", "CoilMaps", "positions", "require_solver", "solver_files"]


class CoilMaps:
    """Receive maps on the object grid, and the transmit scale that comes with them; the field of a
    magnet too (:meth:`take`). The last
    ``SIZE`` are kept: a run of one set of coils draws none again, one that redraws stays bounded."""

    SIZE = 32

    def __init__(self) -> None:
        self._kept: OrderedDict[tuple, Any] = OrderedDict()

    def of(self, scanner: Any, config: Any, name: str, maps: Any, seed: int) -> tuple[Any, Any]:
        """``scanner`` is the library's condition, ``name`` its preset."""
        preset = config.scanners[name]
        drawn = (scanner.field_t, preset.offset_mm, preset.coils.model_dump_json())
        make = COIL_KINDS[preset.coils.kind]
        return self.take(
            (name, seed, *drawn), maps, lambda: make(scanner, config, preset, maps, seed)
        )

    def take(self, what: tuple, maps: Any, make: Callable[[], Any]) -> Any:
        """``make()``, or what it gave before for ``what`` on the object grid of ``maps``."""
        grid = (tuple(map(float, maps.fov_mm)), tuple(maps.pd.shape), str(maps.pd.device))
        key = (*what, *grid)
        made = self._kept.pop(key, None)  # put back last; another loader thread may drop entries
        if made is None:
            made = make()
        while len(self._kept) >= self.SIZE:
            self._kept.popitem(last=False)
        self._kept[key] = made
        return made


def _seeded(scanner: Any, config: Any, preset: Any, maps: Any, seed: int) -> tuple[Any, Any]:
    matrix = pair(config.matrix)
    return twin_library()[1].object_coils(replace(scanner, coil_seed=seed), maps, matrix), None


def _dielectric(scanner: Any, config: Any, preset: Any, maps: Any, seed: int) -> tuple[Any, Any]:
    where = positions(config, maps, preset.offset_mm)
    return dielectric_fields(preset.coils, where, scanner.n_coils, scanner.field_t, seed=seed)


def _wire(scanner: Any, config: Any, preset: Any, maps: Any, coils: list[Any]) -> tuple[Any, Any]:
    where = positions(config, maps, preset.offset_mm)
    coils = [[posed(loop, preset.coils) for loop in coil] for coil in coils]
    kw = {"field_t": scanner.field_t, "b0_axis": scanner.b0_axis}
    return _wires().coil_maps(where, coils, **kw), None


def _wires() -> Any:
    return part("scanners.*.coils.kind", "scanner_fields", ("coil_maps", "loop_ring", "solenoid"))


def _loop_ring(scanner: Any, config: Any, preset: Any, maps: Any, seed: int) -> tuple[Any, Any]:
    row = preset.coils
    ring = _wires().loop_ring(
        scanner.n_coils, array_radius_mm=row.radius_mm, loop_radius_mm=row.loop_radius_mm
    )
    return _wire(scanner, config, preset, maps, [[loop] for loop in ring])


def _solenoid(scanner: Any, config: Any, preset: Any, maps: Any, seed: int) -> tuple[Any, Any]:
    row, n = preset.coils, scanner.n_coils
    wound = _wires().solenoid(n * row.turns, length_mm=row.length_mm, radius_mm=row.radius_mm)
    sections = [wound[i * row.turns : (i + 1) * row.turns] for i in range(n)]
    return _wire(scanner, config, preset, maps, sections)


def _solved(row: Any, where: Any, field_t: float) -> tuple[Any, Any]:
    library = part("scanners.*.coils.solver", "solver_maps", ("solver_maps",))
    coils, transmit = library.solver_maps(row.file, where, field_t=field_t, conjugate=row.conjugate)
    return coils, transmit if row.transmit else None


def _solver(scanner: Any, config: Any, preset: Any, maps: Any, seed: int) -> tuple[Any, Any]:
    return _solved(preset.coils.solver, positions(config, maps, preset.offset_mm), scanner.field_t)


def require_solver(config: Any, name: str) -> None:
    """Read the file of the coils of the scanner ``name`` before any scan: its field, its coils, and the
    volume that was solved, which must hold every image."""
    preset, key = config.scanners[name], f"scanner_twin.scanners.{name}.coils.solver"
    row, n_coils = preset.coils.solver, coil_count(config, name)
    grid = part("scanners.*", "scanner_fields", ("positions",)).positions
    for anatomy in config.protocol_of:
        where = grid((16, 16), (16, 16), fov_of(config, anatomy), offset_mm=preset.offset_mm)
        try:
            coils, transmit = _solved(row, where, preset.field_t or config.field_t)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{key}: {row.file}: {exc}") from exc
        if len(coils) != n_coils:
            raise ValueError(f"{key}: {row.file} has {len(coils)} coils, the scanner {n_coils}")
        if row.transmit and transmit is None:
            raise ValueError(f"{key}.transmit: {row.file} has no b1_plus")


def solver_files(config: Any) -> dict[str, dict[str, str]]:
    """The solver file of the coils of a scanner and of the transmit array of a protocol, with its sha256."""
    rows = {name: scanner.coils.solver for name, scanner in config.scanners.items()} | {
        f"protocols.{name}": row.pulses and row.pulses.transmit
        for name, row in config.protocols.items()
    }
    return {
        name: {"file": row.file, "sha256": sha256_file(row.file)}
        for name, row in rows.items()
        if row is not None
    }


#: ``coils.kind`` to ``(scanner, config, preset, maps, seed) -> (coil maps, transmit scale or None)``.
COIL_KINDS = {
    "seeded": _seeded, "loop_ring": _loop_ring, "solenoid": _solenoid, "dielectric": _dielectric,
    "solver": _solver,
}  # fmt: skip


def positions(config: Any, maps: Any, offset_mm: float) -> Any:
    library = part("scanners.*", "scanner_fields", ("positions",))
    return library.positions(
        tuple(maps.pd.shape), pair(config.matrix), tuple(maps.fov_mm),
        offset_mm=offset_mm, device=maps.pd.device,
    )  # fmt: skip
