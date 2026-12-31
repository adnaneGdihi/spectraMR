"""One HDF5 file per multi-contrast session: the layout, its writer and its reader.

.. code-block:: text

    /                          format='spectramr_session', session_version='1', subject_id,
                               origin='measured'|'simulated', [anatomy], [coil_maps='raise'|'estimate'],
                               [coil_maps_acs_size]
    contrast_order             attribute of /: the names of the groups below, in the scan's order
    contrasts/<name>           attributes: the stated values of ACQUISITION_VALUES and ACQUISITION_NAMES
    contrasts/<name>/kspace    [S, C, H, W] complex64, the scanner's units, one gain for all contrasts
    contrasts/<name>/mask      [S, H, W] uint8, 1 where a sample was measured, else 0
    contrasts/<name>/reference [S, H, W] combined magnitude image of a better scan, same units
    coil_maps                  [S, C, H, W] complex64; attribute normalise (default true)
    contrasts/<name>/coil_maps the same, for that contrast alone
    object/<map>               [S, H, W]: OBJECT_MAPS
    scanner_errors/<name>      SCANNER_ERRORS: [S, H, W] fields, [S, n] numbers, motion_path
                               [S, contrasts, 6, steps] in contrast_order (core.scan_faults)
    faults                     attribute names, of core.scan_faults.FAULTS, whose units they have;
                               faults/strength and faults/known, [names] for the whole session or
                               [contrasts, names] in contrast_order

Whatever is not in the file is unknown, never zero. A contrast without ``kspace`` was not scanned.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.plane._native import native
from spectramr.data.plane.datasets._scanner_twin_targets import unit_coils
from spectramr.data.readers import Selector, read
from spectramr.data.readers.containers import has_member, list_members, read_attrs
from spectramr.data.session_faults import Faults
from spectramr.data.session_values import (
    ACQUISITION_NAMES,
    ACQUISITION_VALUES,
    checked_slice,
    stated_values,
)

__all__ = [
    "ACQUISITION_NAMES",
    "ACQUISITION_VALUES",
    "OBJECT_MAPS",
    "SCANNER_ERRORS",
    "ContrastScan",
    "SessionFile",
    "SessionRecord",
    "is_session_file",
    "write_session_file",
]

logger = logging.getLogger(__name__)

FORMAT, VERSION = "spectramr_session", "1"
ORIGINS, COIL_MAP_POLICIES = ("measured", "simulated"), ("raise", "estimate")
#: ``pd`` and ``perfusion`` are in the k-space's units, the others in ms, mm^2/s or 0 to 1.
OBJECT_MAPS = ("t1_ms", "t2_ms", "pd", "adc", "perfusion", "ppm", "map_mask", "lesion_mask")
SCANNER_ERRORS = ("b0_hz", "b1", "delay_us", "motion", "motion_path")
_GROUPS = ("contrasts", "coil_maps", "object", "scanner_errors", "faults")
_ROOT = {
    "format", "session_version", "subject_id", "origin", "anatomy", "coil_maps",
    "coil_maps_acs_size", "contrast_order",
}  # fmt: skip


@dataclass(frozen=True)
class ContrastScan:
    """One contrast: the values it states, and its arrays where it was scanned."""

    stated: Mapping[str, Any]
    kspace: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    reference: torch.Tensor | None = None
    coil_maps: torch.Tensor | None = None


@dataclass(frozen=True)
class SessionRecord:
    """What :func:`write_session_file` writes. A field left out is unknown."""

    subject_id: str
    origin: str
    contrasts: Mapping[str, ContrastScan]
    coil_maps: torch.Tensor | None = None
    normalise_maps: bool = True  # to a unit root sum of squares when served
    coil_maps_policy: str = "raise"
    coil_maps_acs_size: int | None = None
    anatomy: str | None = None
    object_maps: Mapping[str, torch.Tensor] = field(default_factory=dict)
    scanner_errors: Mapping[str, torch.Tensor] = field(default_factory=dict)
    faults: Faults | None = None


def _refuse_unknown(where: str, found: Any, known: Any) -> None:
    if unknown := sorted(set(found) - set(known)):
        raise ValueError(f"{where}: unknown {unknown}; the session layout has {sorted(known)}")


def write_session_file(path: str | Path, record: SessionRecord) -> Path:
    """Write ``record``, then read its header back, so that no file is left that cannot be read."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; a session file is not written over")
    arrays: dict[str, np.ndarray] = {}
    groups: dict[str, dict[str, Any]] = {}

    def put(key: str, value: torch.Tensor | None, dtype: torch.dtype) -> None:
        if value is not None:
            arrays[key] = np.ascontiguousarray(value.detach().cpu().to(dtype).numpy())

    for name, scan in record.contrasts.items():
        where = f"contrasts/{name}"
        groups[where] = {k: v for k, v in scan.stated.items() if v is not None}
        put(f"{where}/kspace", scan.kspace, torch.complex64)
        put(f"{where}/mask", scan.mask, torch.uint8)
        put(f"{where}/reference", scan.reference, torch.float32)
        put(f"{where}/coil_maps", scan.coil_maps, torch.complex64)
    put("coil_maps", record.coil_maps, torch.complex64)
    notes = {k: {"normalise": record.normalise_maps} for k in arrays if k.endswith("coil_maps")}
    for name, value in record.object_maps.items():
        put(f"object/{name}", value, torch.float32)
    for name, value in record.scanner_errors.items():
        put(f"scanner_errors/{name}", value, torch.float32)
    if (faults := record.faults) is not None:
        groups["faults"] = {"names": list(faults.names)}
        put("faults/strength", faults.strength, torch.float32)
        put("faults/known", faults.known, torch.uint8)
    root = {
        "format": FORMAT,
        "session_version": VERSION,
        "subject_id": record.subject_id,
        "origin": record.origin,
        "contrast_order": list(record.contrasts),
        "coil_maps": record.coil_maps_policy,
        "coil_maps_acs_size": record.coil_maps_acs_size,
        "anatomy": record.anatomy,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    native.write_h5(
        path, arrays, compression="gzip", compression_opts=1, groups=groups, dataset_attrs=notes,
        attrs={k: v for k, v in root.items() if v is not None},
        chunks={k: (1, *a.shape[1:]) for k, a in arrays.items() if a.ndim > 2},
    )  # fmt: skip
    try:
        written = SessionFile(path)
        if written.faults is not None:
            written.faults.per_contrast(len(written.names))
    except ValueError:
        path.unlink()
        raise
    return path


def is_session_file(path: str | Path) -> bool:
    """Whether ``path`` is an HDF5 file that declares this layout."""
    path = Path(path)
    if path.suffix not in (".h5", ".hdf5") or not path.is_file():
        return False
    try:
        return read_attrs(path).get("format") == FORMAT
    except (OSError, NotImplementedError) as exc:  # not HDF5, or a type this layout never has
        logger.info("%s is not read as a session file: %s", path, exc)
        return False


class SessionFile:
    """A session file with its header read and checked; arrays are read one slice at a time."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        attrs = read_attrs(self.path)
        if attrs.get("format") != FORMAT or str(attrs.get("session_version")) != VERSION:
            raise ValueError(f"{self.path}: not a {FORMAT} file of session_version '{VERSION}'")
        _refuse_unknown(f"{self.path} attributes", attrs, _ROOT)
        if absent := sorted({"subject_id", "origin", "contrast_order"} - set(attrs)):
            raise ValueError(f"{self.path}: the attributes {absent} are missing")
        self.subject = str(attrs["subject_id"])
        self.origin = str(attrs["origin"])
        self.anatomy = attrs.get("anatomy")
        self.coil_maps_policy = str(attrs.get("coil_maps", "raise"))
        self.coil_maps_acs_size = attrs.get("coil_maps_acs_size")
        if self.origin not in ORIGINS or self.coil_maps_policy not in COIL_MAP_POLICIES:
            raise ValueError(
                f"{self.path}: origin {self.origin!r} is one of {ORIGINS}, coil_maps "
                f"{self.coil_maps_policy!r} one of {COIL_MAP_POLICIES}"
            )
        top = [m.name for m in list_members(self.path)]
        _refuse_unknown(str(self.path), top, _GROUPS)
        held = list_members(self.path, "contrasts") if "contrasts" in top else []
        groups = [m.name for m in held]
        self.names = [str(n) for n in np.atleast_1d(attrs["contrast_order"])]
        if sorted(self.names) != sorted(groups) or not self.names:
            raise ValueError(f"{self.path}: contrast_order {self.names}, the groups are {groups}")
        self.shapes = self._shapes(top)
        self.scanned = [n for n in self.names if f"contrasts/{n}/kspace" in self.shapes]
        self._check_shapes()
        self.stated = {n: self._stated(n) for n in self.names}

    def _stated(self, name: str) -> dict[str, Any]:
        found = read_attrs(self.path, f"contrasts/{name}")
        _refuse_unknown(
            f"{self.path} contrast {name}", found, (*ACQUISITION_VALUES, *ACQUISITION_NAMES)
        )
        return stated_values(f"{self.path} contrast {name}", found, self.slices)

    def _shapes(self, top: list[str]) -> dict[str, tuple[int, ...]]:
        arrays = ("kspace", "mask", "reference", "coil_maps")
        known: dict[str, tuple[str, ...]] = {f"contrasts/{n}": arrays for n in self.names}
        known |= {"object": OBJECT_MAPS, "scanner_errors": SCANNER_ERRORS}
        known["faults"] = ("strength", "known")
        out = {m.name: tuple(m.shape or ()) for m in list_members(self.path) if m.kind == "dataset"}
        for group, members in known.items():
            if group.split("/")[0] in top:
                found = list_members(self.path, group)
                _refuse_unknown(f"{self.path} {group}", [m.name for m in found], members)
                out |= {f"{group}/{m.name}": tuple(m.shape or ()) for m in found}
        return out

    def _check_shapes(self) -> None:
        if not self.scanned:
            raise ValueError(f"{self.path}: no contrast holds a kspace")
        full = self.shapes[f"contrasts/{self.scanned[0]}/kspace"]
        if len(full) != 4:
            raise ValueError(f"{self.path}: kspace is [slice, coil, row, column], got {full}")
        image = (full[0], *full[2:])
        for key, shape in ((k, s) for k, s in self.shapes.items() if not k.startswith("faults/")):
            leaf = key.rsplit("/", 1)[-1]
            if leaf == "motion_path":
                ok = len(shape) == 4 and shape[:3] == (full[0], len(self.names), 6)
            elif leaf in ("delay_us", "motion"):
                ok = len(shape) == 2 and shape[0] == full[0]
            else:
                ok = shape == (full if leaf in ("kspace", "coil_maps") else image)
            if not ok:
                raise ValueError(f"{self.path}: {key} is {shape} beside a k-space of {full}")
        for name in self.names:
            held = {k for k in ("kspace", "mask", "reference", "coil_maps")
                    if f"contrasts/{name}/{k}" in self.shapes}  # fmt: skip
            if held and not {"kspace", "mask"} <= held:
                raise ValueError(
                    f"{self.path} contrast {name}: {sorted(held)} without kspace and mask"
                )

    @property
    def slices(self) -> int:
        return self.shapes[f"contrasts/{self.scanned[0]}/kspace"][0]

    @cached_property
    def faults(self) -> Faults | None:
        """The ``faults`` group; None: nothing is known about faults, not that there are none."""
        if not has_member(self.path, "faults"):
            return None
        names = np.atleast_1d(read_attrs(self.path, "faults")["names"])
        strength, known = (
            read(self.path, Selector(key=f"faults/{k}")).array for k in ("strength", "known")
        )
        return Faults(tuple(map(str, names)), strength, known.to(torch.bool))

    def plane(self, key: str, index: int) -> torch.Tensor | None:
        """Slice ``index`` of the dataset ``key``; None when the file does not hold it. Values that a
        reconstruction would take for a measurement raise."""
        if key not in self.shapes:
            return None
        value = read(self.path, Selector(index=(index,), key=key)).array
        return checked_slice(f"{self.path}: slice {index} of {key}", key.rsplit("/", 1)[-1], value)

    def maps_key(self, name: str) -> str | None:
        """The dataset of the maps of one contrast: its own, else the shared one, else None."""
        own = f"contrasts/{name}/coil_maps"
        return next((k for k in (own, "coil_maps") if k in self.shapes), None)

    def coil_maps(self, key: str, index: int) -> torch.Tensor | None:
        """Slice ``index`` of the maps ``key`` (:meth:`maps_key`), of unit norm unless stored so."""
        maps = self.plane(key, index)
        if maps is None or not bool(read_attrs(self.path, key).get("normalise", True)):
            return maps
        return unit_coils(maps)[0]
