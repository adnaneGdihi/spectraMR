"""The off-resonance of the gas of a patient, added to the field of the scanner. All data is
SIMULATED."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from spectramr.config.schemas.data.scanner_twin_patient_field import tissue_moves
from spectramr.config.schemas.data.scanner_twin_volume import slab_of
from spectramr.data.plane.datasets._scanner_twin_body import spec_of
from spectramr.data.plane.datasets._scanner_twin_carried import b0_direction
from spectramr.data.plane.datasets._scanner_twin_implants import with_implant_field
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_magnetic import with_magnetic_field
from spectramr.data.plane.datasets._scanner_twin_slice_blood import record_of

__all__ = ["GasFields"]

#: Loader threads share a scanner; of a module, because a scanner is pickled.
_KEEPING = threading.Lock()


class GasFields:
    """The off-resonance that the gas of a patient adds to that of the scanner, and how far it changes
    across a voxel, kept for the patient's other scans. A lesion does not change them."""

    _SIZE = 256

    def __init__(self, labelled: Any = None) -> None:
        self._kept: dict[tuple, Any] = {}
        self._labelled = labelled  #: the patients whose air is that of a label volume

    def of(
        self, maps: Any, volume: Any = None, offset_mm: float = 0.0, *, shim: int = 2,
        parts: bool = False, b0: Any = None,
    ) -> Any:  # fmt: skip
        """``b0_hz`` on the object grid of ``maps``, ``offset_mm`` from the reference slice; with
        ``volume``, the config's slab around that slice, a layer per partition. ``parts``: what the tissue
        and what the shim makes, apart. ``b0``: the direction of the static field; None: the anatomy's."""
        if maps.record.get("pathology") == "labels":
            return self._labelled.field(maps, volume is not None, b0)
        name, size = "patient_b0", self._SIZE
        extra: dict[str, Any] = {"shim": shim, "b0": b0, **({"parts": True} if parts else {})}
        if volume is not None:
            name, size = "volume_b0", max(1, self._SIZE // volume.partitions)
            extra |= {"slices": volume.partitions, "slice_mm": volume.slice_mm}
        library = part("susceptibility", "patient_susceptibility", (name,))
        make = getattr(library, name)
        return self._field(maps, offset_mm, "b0", make, size, **extra)

    def spread(self, maps: Any, offset_mm: float = 0.0, *, shim: int = 2, b0: Any = None) -> Any:
        """The library's ``b0_spread_hz`` of that field over the voxels of ``maps``."""
        library = part(
            "susceptibility_dephasing", "patient_susceptibility",
            ("patient_b0_spread", "intravoxel_spread"),
        )  # fmt: skip

        def make(spec: Any, **grid: Any) -> Any:
            both = library.patient_b0_spread(spec, slice_mm=float(maps.slice_mm), **grid)
            return library.intravoxel_spread(*both)

        what = ("spread", float(maps.slice_mm))
        return self._field(maps, offset_mm, what, make, self._SIZE, shim=shim, b0=b0)

    def _field(
        self, maps: Any, offset_mm: float, what: Any, make: Callable[..., Any], size: int,
        **extra: Any,
    ) -> Any:  # fmt: skip
        spec, grid = spec_of(maps, healthy=True)
        grid |= extra
        body = (spec.anatomy, spec.seed, spec.details, spec.demographics)
        key = (what, offset_mm, *body, *(str(v) for v in grid.values()))
        made = self._kept.get(key)
        if made is None:
            at = {"offset_mm": offset_mm} if offset_mm else {}
            made = make(spec, **grid, **at)
            with _KEEPING:
                while len(self._kept) >= size:
                    del self._kept[next(iter(self._kept))]
                self._kept[key] = made
        return made

    def added(
        self, config: Any, condition: Any, maps: Any, layers: list[Any] | None = None
    ) -> Any:  # fmt: skip
        """``condition`` with that field, and those of iron and metal, where ``config`` asks for them, of all
        ``layers`` of a slab. An ideal target scanner has a uniform field, so its scan has none."""
        condition = self._air(config, condition, maps)
        return _of_matter(config, condition, maps if layers is None else layers)

    def _air(self, config: Any, condition: Any, maps: Any) -> Any:
        shim, slab, b0 = config.susceptibility_shim, slab_of(config), b0_direction(condition.scanner)
        if not config.susceptibility:
            return condition
        if tissue_moves(config):
            tissue, field = self.of(maps, slab, shim=shim, parts=True, b0=b0)
            condition = condition._replace(carried=tissue)
        else:
            field = self.of(maps, slab, shim=shim, b0=b0)
        return self._with(config, condition, condition.scanner.b0_hz + field, maps, 0.0)

    def beside(self, config: Any, condition: Any, central: Any, maps: Any) -> Any:
        """``condition`` of the slice ``central`` as the neighbouring slice ``maps`` is scanned."""
        if not config.susceptibility:
            return _of_matter(config, condition, maps)
        offset = float(record_of(maps)["slice_z_mm"] - record_of(central)["slice_z_mm"])
        shim, b0 = config.susceptibility_shim, b0_direction(condition.scanner)
        if tissue_moves(config):
            (_, own), (there, field) = (
                self.of(m, offset_mm=z, shim=shim, parts=True, b0=b0)
                for m, z in ((central, 0.0), (maps, offset))
            )
            had = 0.0 if condition.magnetic is None else condition.magnetic
            if condition.implant is not None:
                had = had + condition.implant.b0_hz
            condition = condition._replace(carried=there + had)
        else:
            own = self.of(central, shim=shim, b0=b0)
            field = self.of(maps, offset_mm=offset, shim=shim, b0=b0)
        field = condition.scanner.b0_hz - own + field
        return _of_matter(config, self._with(config, condition, field, maps, offset), maps)

    def _with(self, config: Any, condition: Any, field: Any, maps: Any, offset_mm: float) -> Any:
        """``condition`` with the off-resonance ``field`` and, if asked for, its spread."""
        dephasing = config.susceptibility_dephasing
        lost = {}
        if dephasing:
            lost["b0_spread_hz"] = self.spread(
                maps, offset_mm, shim=config.susceptibility_shim, b0=b0_direction(condition.scanner)
            )
        return condition._replace(scanner=replace(condition.scanner, b0_hz=field, **lost))


def _of_matter(config: Any, condition: Any, maps: Any) -> Any:
    """``condition`` with the fields of blood, iron and metal in ``maps``, in the place of any it had."""
    return with_implant_field(config, with_magnetic_field(config, condition, maps), maps)
