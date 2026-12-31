"""Patients of ``brain/labelled`` and ``knee/labelled``: a tissue label volume of the user's own as the
object the twin scans. The shapes are the user's; the values and every acquisition are SIMULATED."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import replace
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_draw_patient import drawn_fields
from spectramr.config.schemas.data.scanner_twin_labelled import LABELLED_ANATOMIES
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.seeding import generator_from_seed
from spectramr.data.affine_ops import axcodes
from spectramr.data.encodings import read_nifti
from spectramr.data.nifti_export import zooms_from_affine
from spectramr.data.plane.datasets._growth_grid import growth_grid
from spectramr.data.plane.datasets._measured_images import resample
from spectramr.data.plane.datasets._scanner_twin_carried import b0_direction
from spectramr.data.plane.datasets._scanner_twin_library import part

__all__ = ["LABELLED_CLASSES", "LabelledPatients", "labelled_facts", "require_labelled"]

_KNOB = "labelled"
#: Class name to (anatomy, pathology, stage), as the other patient classes are spelled.
LABELLED_CLASSES = {f"{a}/{_KNOB}": (a, _KNOB, None) for a in LABELLED_ANATOMIES}
_OVERSAMPLE = 2
_MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
#: Loader threads share a scanner; of a module, because a scanner is pickled.
_KEEPING = threading.Lock()


class _Volume(NamedTuple):
    """Some neighbouring slices of a subject on the grid of its file."""

    slices: tuple[Any, ...]
    first: int  #: index in the file, counted from the feet, of the first of them
    b0_hz: dict[Any, Any]  #: (slice, y, x) the off-resonance of the air, per direction of a scanner's field


def _library(*names: str) -> Any:
    return part(_KNOB, "labelled_head", ("patient_from_labels", *names))


class LabelledPatients:
    """The subjects of ``config.labelled``. The volumes last asked for are kept in memory."""

    _SIZE = 8

    def __init__(self, config: Any) -> None:
        self.config, self.row = config, config.labelled
        [name] = [p for p in config.patients if p in LABELLED_CLASSES]
        self.anatomy = LABELLED_CLASSES[name][0]
        slab = config.volume.partitions if config.volume else 2 * (config.neighbor_slices or 0) + 1
        self._reach = (slab // 2, slab - 1 - slab // 2)  #: slices below and above the drawn one
        self._kept: OrderedDict[tuple, _Volume] = OrderedDict()

    def _volume(self, subject: str, field_t: float, device: Any) -> _Volume:
        key = (subject, field_t, str(device))
        with _KEEPING:
            made = self._kept.pop(key, None)
            if made is None:
                made = self._read(subject, field_t, device)
            while len(self._kept) >= self._SIZE:
                self._kept.popitem(last=False)
            self._kept[key] = made
        return made

    def _read(self, subject: str, field_t: float, device: Any) -> _Volume:
        path, row = self.row.pattern.format(subject=subject), self.row
        volume, affine = read_nifti(path)
        labels = volume[0].round().to(torch.int32)
        if len(volume) != 1 or not torch.equal(labels.to(volume.dtype), volume[0]):
            raise ValueError(f"scanner_twin.labelled: {path} is not one volume of whole numbers")
        library = _library("maps_b0")
        stack = library.patient_from_labels(
            labels.to(device), dict(row.names), spacing_mm=zooms_from_affine(affine),
            axes="".join(axcodes(affine)), field_t=field_t, anatomy=self.anatomy, values=_values(row),
        )  # fmt: skip
        if abs(stack[0].slice_mm - row.slice_mm) > 0.01 * row.slice_mm:
            raise ValueError(
                f"scanner_twin.labelled.slice_mm is {row.slice_mm:g}; the slices of {path} are "
                f"{stack[0].slice_mm:g} mm thick"
            )
        z = [m.record["slice_z_mm"] for m in stack]
        half = 0.5 * stack[0].slice_mm
        drawn = [
            i for i, v in enumerate(z) if row.slice_z_mm[0] - half <= v < row.slice_z_mm[1] + half
        ]
        low, high = (drawn[0] - self._reach[0], drawn[-1] + self._reach[1]) if drawn else (-1, 0)
        if low < 0 or high >= len(stack):
            raise ValueError(
                f"scanner_twin.labelled.slice_z_mm {row.slice_z_mm}: {path} has slices from {z[0]:g} to "
                f"{z[-1]:g} mm, and an item needs {self._reach} below and above the one it draws"
            )
        kept = slice(low, high + 1)
        field = {}
        if self.config.susceptibility:
            here = [
                s for s in self.config.scanners.values()
                if (s.field_t or self.config.field_t) == field_t
            ]  # fmt: skip
            for b0 in {b0_direction(s) for s in here}:
                air = library.maps_b0(stack, shim=self.config.susceptibility_shim, b0=b0)
                field[b0] = air[kept].clone()
        slices = tuple(self._inside(m, path) for m in stack[kept])
        return _Volume(slices, low, field)

    def _inside(self, maps: Any, path: str) -> Any:
        """``maps``, whose tissue must lie in the field of view of the twin."""
        for axis, size in enumerate(maps.pd.shape):
            seen = (maps.labels != maps.label_names.index("background")).any(1 - axis).nonzero()
            if not len(seen):
                continue
            cell = maps.fov_mm[axis] / size
            ends = (int(seen[0]) - size / 2, int(seen[-1]) + 1 - size / 2)
            need = 2 * cell * max(abs(v) for v in ends)
            if need > self.config.fov_mm[self.anatomy] + cell:
                raise ValueError(
                    f"scanner_twin.fov_mm.{self.anatomy}: {path} needs {need:.0f} mm, or it is cut off"
                )
        return maps

    def _on_object_grid(self, maps: Any) -> Any:
        """``maps`` on the object grid of the twin: each cell takes the voxel at its centre, or the average
        of several where the voxels are finer."""
        fov, cells = self.config.fov_mm[self.anatomy], self.config.matrix * _OVERSAMPLE
        voxel = tuple(f / n for f, n in zip(maps.fov_mm, maps.pd.shape, strict=True))
        n = cells * max(1, math.ceil(fov / cells / min(voxel) - 1e-6))
        out = {k: resample(getattr(maps, k).float(), voxel, n, fov, "nearest") for k in _MAPS}
        out["labels"] = out["labels"].to(maps.labels.dtype)
        for name in ("t1_ms", "t2_ms"):  # air has the times it has in the library's maps
            out[name] = torch.where(out[name] > 0, out[name], 1.0)
        fine = replace(maps, fov_mm=(float(fov), float(fov)), oversample=_OVERSAMPLE, **out)
        if n == cells:
            return fine
        return replace(
            growth_grid().sample_maps(fine, (cells, cells), oversample=_OVERSAMPLE),
            record=maps.record,
        )

    def slices(self, subject: str, seed: int, field_t: float, device: Any) -> list[Any]:
        """The maps of the slice the patient ``seed`` draws and of its neighbours, from the feet up."""
        volume = self._volume(subject, field_t, device)
        below, above = self._reach
        choices = len(volume.slices) - below - above
        first = int(torch.randint(choices, (1,), generator=generator_from_seed(seed)))
        out = []
        for i, maps in enumerate(
            volume.slices[first : first + below + above + 1], volume.first + first
        ):
            record = {k: v for k, v in maps.record.items() if k != "volume"}
            own = {"patient_seed": seed, "subject": subject, "slice": i}
            out.append(self._on_object_grid(replace(maps, record={**record, **own})))
        return out

    def render(self, seed: int, subject: str, field_t: float, device: Any) -> Any:
        """The maps of the slice that the patient ``seed`` draws."""
        return self.slices(subject, seed, field_t, device)[self._reach[0]]

    def field(self, maps: Any, slab: bool, b0: Any = None) -> Any:
        """The off-resonance of the air on the object grid of ``maps``; with ``slab``, of every slice of the
        slab around it. ``b0`` as in ``GasFields.of``, a direction of one of the scanners."""
        volume = self._volume(maps.record["subject"], maps.field_t, maps.pd.device)
        at, native = maps.record["slice"] - volume.first, volume.slices[0]
        voxel = tuple(f / n for f, n in zip(native.fov_mm, native.pd.shape, strict=True))
        where = range(at - self._reach[0], at + self._reach[1] + 1) if slab else (at,)
        cells = maps.pd.shape[-1]
        found = [resample(volume.b0_hz[b0][i], voxel, cells, maps.fov_mm[1], "bilinear") for i in where]
        return torch.stack(found) if slab else found[0]


def _values(row: Any) -> dict[str, dict[str, float]]:
    return {name: value.given() for name, value in row.values.items()}


def require_labelled(config: Any) -> None:
    """Ask the library for the values of every name at every field of the run, before any file is read."""
    if (row := config.labelled) is None:
        return
    numbers = torch.tensor(sorted(row.names), dtype=torch.int32)
    for field_t in drawn_fields(config):
        try:
            _library().patient_from_labels(
                numbers[None, None], dict(row.names), spacing_mm=(1.0, 1.0, 1.0), field_t=field_t,
                values=_values(row),
            )  # fmt: skip
        except ValueError as exc:
            raise ValueError(f"scanner_twin.labelled: {exc}") from exc


def labelled_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the block; empty without it."""
    if config.labelled is None:
        return {}
    given = "scanner_twin.labelled.values; the others: tissue table of spectramr_io, one value per tissue"
    return {_KNOB: {**stated(config.labelled), "tissue_values": given}}
