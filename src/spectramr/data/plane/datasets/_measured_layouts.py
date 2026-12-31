"""How the files of measured T1, T2 and M0 volumes are laid out (``scanner_twin.measured.layout``).

Each layout is a registered reader that states units, axes and voxel size and checks what a file
says of them; a file that says otherwise, is missing or cannot be read raises with its name."""

from __future__ import annotations

import glob
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_measured import MEASURED_LAYOUTS
from spectramr.data.readers import read

__all__ = ["READERS", "MeasuredLayout", "Slab", "measured_layout", "register_layout"]


class Slab(NamedTuple):
    #: ``(map, slice, y, x)`` of T1 (ms), T2 (ms), M0 and ADC (mm^2/s) if read; the first row is
    #: anterior, the first column left, the first slice inferior.
    maps: torch.Tensor
    #: In-plane voxel ``(dy, dx)``, mm.
    voxel: tuple[float, float]
    slice_mm: float


READERS: dict[str, type[MeasuredLayout]] = {}


def register_layout(name: str) -> Callable[[type[MeasuredLayout]], type[MeasuredLayout]]:
    """Registers the decorated reader as the layout ``name`` of the schema's table."""

    def add(reader: type[MeasuredLayout]) -> type[MeasuredLayout]:
        if name not in MEASURED_LAYOUTS or name in READERS:
            raise ValueError(f"measured layout {name!r} has no row in MEASURED_LAYOUTS or has two")
        READERS[name] = reader
        return reader

    return add


def measured_layout(measured: Any) -> MeasuredLayout:
    """The reader of ``scanner_twin.measured``, with every file of its people found."""
    if measured.layout is None:
        return MeasuredLayout(measured)
    return READERS[measured.layout](measured)


class MeasuredLayout:
    """The files of ``measured.pattern``: T1 and T2 in seconds on right-anterior-superior axes,
    taken as declared by the arm."""

    #: Factor from the file's T1 and T2 to ms.
    to_ms = 1e3
    #: Voxels between the brain and the scalp, for ``head_and_brain``.
    margin = 3
    #: Whether noise beside the head is dropped, for ``head_and_brain``.
    one_piece = False

    def __init__(self, measured: Any) -> None:
        self.measured = measured
        self.names = ("T1", "T2", "M0", "ADC") if measured.adc else ("T1", "T2", "M0")
        self.scans: tuple[str, ...] = tuple(measured.scanners or ("",))
        for volunteer in (*measured.train, *measured.probe, *measured.heldout):
            for scan in self.scans:
                for name in self.names:
                    self.path(volunteer, scan, name)

    def record(self) -> dict[str, Any]:
        """What provenance says of the files; empty for a pattern, which the config states."""
        if self.measured.layout is None:
            return {}
        return {
            "layout": self.measured.layout,
            "scanners": list(self.scans),
            "repeat": self.measured.repeat,
            "field_t": self.measured.field_t,
            "stored_unit": {1.0: "ms", 1e3: "s"}[self.to_ms],
            "reader": (type(self).__doc__ or "").split("\n")[0],
        }

    def pattern(self, volunteer: str, scan: str, name: str) -> str:
        return self.measured.pattern.format(volunteer=volunteer, map=name)

    def path(self, volunteer: str, scan: str, name: str) -> str:
        pattern = self.pattern(volunteer, scan, name)
        found = sorted(glob.glob(pattern))
        if len(found) != 1:
            source = "pattern" if self.measured.layout is None else f"layout {self.measured.layout}"
            raise FileNotFoundError(
                f"scanner_twin.measured.{source} must match one file per map, {pattern!r} matches "
                f"{len(found)}"
            )
        return found[0]

    def check(self, path: str, record: Any) -> None:
        """Raise when the header of ``path`` differs from what this layout states."""

    def oriented(self, slab: torch.Tensor) -> torch.Tensor:
        """``(x, y, slice)`` as stored to ``(slice, y, x)`` with the anterior row first."""
        return slab.permute(2, 1, 0).flip(1)

    def _read(self, path: str) -> tuple[torch.Tensor, list[float]]:
        """The kept slices of a file, and its voxel size along its own axes."""
        try:
            record = read(Path(path))
        except Exception as exc:
            raise ValueError(f"the measured map {path} cannot be read: {exc}") from exc
        if record.array.ndim != 3:
            raise ValueError(f"the measured map {path} is not a volume: {record.array.shape}")
        self.check(path, record)
        first, last = self.measured.slices
        if record.array.shape[-1] <= last:
            raise ValueError(
                f"scanner_twin.measured.slices {self.measured.slices}: {path} has "
                f"{record.array.shape[-1]} slices"
            )
        affine = torch.as_tensor(record.attrs["affine"], dtype=torch.float64)
        size = affine[:3, :3].square().sum(0).sqrt().tolist()
        return record.array[:, :, first : last + 1].float(), size

    def slab(self, volunteer: str, scan: str) -> Slab:
        maps, voxel = [], None
        for name in self.names:
            path = self.path(volunteer, scan, name)
            stored, size = self._read(path)
            if voxel not in (None, size):
                raise ValueError(f"the maps of {volunteer} differ in voxel size: {voxel}, {size}")
            voxel = size
            maps.append(self.oriented(self.values(path, name, stored)))
        t1, t2, m0, *adc = maps
        assert voxel is not None  # three maps were read
        self._fills(volunteer, voxel[2], adc)
        stack = torch.stack([t1 * self.to_ms, t2 * self.to_ms, m0, *adc])
        return Slab(stack, (voxel[1], voxel[0]), voxel[2])

    def values(self, path: str, name: str, stored: torch.Tensor) -> torch.Tensor:
        return stored.nan_to_num()

    def _fills(self, volunteer: str, thickness: float, adc: list[torch.Tensor]) -> None:
        layers, slice_mm = self.measured.layers, self.measured.slice_mm
        if layers > 1 and abs(layers * thickness - slice_mm) > 0.01 * slice_mm:
            raise ValueError(
                f"scanner_twin.measured: {layers} layers of {thickness:g} mm ({volunteer}) do not "
                f"fill slice_mm {slice_mm:g}"
            )
        if adc and not 1e-4 < float(adc[0][adc[0] > 0].median()) < 5e-3:
            raise ValueError(f"the ADC map of {volunteer} is not in mm^2/s")


class _Published(MeasuredLayout):
    """A published data set: its files must be what the layout states."""

    shape: tuple[int | None, ...]
    voxel_mm: float
    #: Whether the header states its axes; without, the layout's own statement holds.
    stated: bool
    one_piece = True

    def check(self, path: str, record: Any) -> None:
        shape, affine = tuple(record.array.shape), torch.as_tensor(record.attrs["affine"])
        wanted = self.voxel_mm * torch.eye(3, dtype=torch.float64)
        coded = bool(record.attrs["sform_code"] or record.attrs["qform_code"])
        axes = affine[:3, :3] if self.stated else affine[:3, :3].abs()
        if (
            any(want not in (None, n) for n, want in zip(shape, self.shape, strict=True))
            or coded != self.stated
            or not torch.allclose(axes.double(), wanted, atol=1e-3)
        ):
            raise ValueError(
                f"{path} is not laid out as {self.measured.layout} states: shape {shape}, "
                f"orientation {'stated' if coded else 'not stated'}, affine {affine[:3, :3].tolist()}"
            )

    def values(self, path: str, name: str, stored: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(stored).all() or bool((stored < 0).any()) or not bool(stored.any()):
            raise ValueError(f"{path} holds NaN, infinite or negative values, or nothing at all")
        if name in _TISSUE_MS:
            low, high = _TISSUE_MS[name]
            middle = float(stored[stored > 0].median()) * self.to_ms
            if not low < middle < high:
                raise ValueError(
                    f"{path}: a median {name} of {middle:g} ms: not in the unit stated"
                )
        return stored


#: Where the median of a head's T1 and T2 lies, ms: wide enough for 1.5 T and 3 T, and far from
#: a unit mistaken by 1000.
_TISSUE_MS = {"T1": (300.0, 3500.0), "T2": (20.0, 400.0)}


#: Scanner to the tag its file names carry.
_CAMBRIDGE_TAGS = {
    "3T_SiteA": "3T",
    "1_5T_SiteA": "1p5T",
    "1_5T_SiteB": "1p5Tcam",
    "1_5T_SiteWB": "1p5TcamWB",
}

#: Files whose number is another person's: rigid registration of the T1 maps gives Sub5 and Sub8 of
#: this scanner to each other, with every other number and scanner agreeing.
_CAMBRIDGE_FILES = {("1_5T_SiteB", "Sub5"): "Sub8", ("1_5T_SiteB", "Sub8"): "Sub5"}


@register_layout("cambridge_mrf")
class CambridgeMrf(_Published):
    """Nine people on four scanners, twice each: 2 mm isotropic, seconds, axes stated as RAS."""

    shape = (128, 128, None)
    voxel_mm = 2.0
    stated = True

    def pattern(self, volunteer: str, scan: str, name: str) -> str:
        folder = Path(self.measured.root) / f"maps{scan}" / f"maps{scan}"
        number = _CAMBRIDGE_FILES.get((scan, volunteer), volunteer)
        file = f"{number}_rep{self.measured.repeat}_{_CAMBRIDGE_TAGS[scan]}_*{name}*.nii"
        return str(folder / file)


@register_layout("zenodo_8234101")
class Zenodo8234101(_Published):
    """Five people on three 3 T scanners, twice each: 1 mm isotropic, ms.

    The headers state no orientation. The axes are left, posterior and superior: of the four in-plane
    flips this one gave the best rigid registration to the same person's T1-weighted image, whose
    header does state its axes, on every person and scanner."""

    to_ms = 1.0
    margin = 6
    shape = (300, 300, 144)
    voxel_mm = 1.0
    stated = False

    def pattern(self, volunteer: str, scan: str, name: str) -> str:
        visit = f"{volunteer}_{scan}"
        folder = (
            Path(self.measured.root) / volunteer / visit / f"{visit}_acq_{self.measured.repeat}"
        )
        return str(folder / "Unprocessed_NIFTI" / f"MRF_{name}.nii.gz")

    def oriented(self, slab: torch.Tensor) -> torch.Tensor:
        return slab.permute(2, 1, 0).flip(2)
