"""Reader registry and the ``read`` facade: one file (or DICOM series) to one ``RawRecord``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from spectramr.data.readers.records import (
    READ_ATTR_KEYS,
    ArrayHeader,
    Place,
    RawRecord,
    ReadAttrs,
)
from spectramr.data.readers.selector import (
    FLOAT_DTYPES,
    MODES,
    Index,
    Selector,
    as_selector,
    slice_index_tuple,
)

ReadFn = Callable[[Path, "Selector", "Tensor | None"], "RawRecord"]
SniffFn = Callable[[Path], bool]
HeadersFn = Callable[[Path], "tuple[ArrayHeader, ...]"]
PlacesFn = Callable[[Path], "Mapping[str | None, Place | None]"]


@dataclass(frozen=True)
class ReaderSpec:
    name: str
    read: ReadFn
    extensions: tuple[str, ...]
    sniff: SniffFn | None
    #: Content test consulted before the extension, for a format whose extension is shared.
    claims: SniffFn | None = None
    takes_include: bool = False
    headers: HeadersFn | None = None
    takes_float_dtype: bool = False
    takes_mode: bool = False
    #: Shape and affine of each volume of a file, for a format that says where its voxels lie.
    places: PlacesFn | None = None


_READERS: dict[str, ReaderSpec] = {}
_BY_EXTENSION: dict[str, str] = {}
_CLAIMANTS: list[ReaderSpec] = []


def register_reader(
    name: str,
    *,
    extensions: tuple[str, ...] = (),
    sniff: SniffFn | None = None,
    claims: SniffFn | None = None,
    takes_include: bool = False,
    headers: HeadersFn | None = None,
    takes_float_dtype: bool = False,
    takes_mode: bool = False,
    places: PlacesFn | None = None,
) -> Callable[[ReadFn], ReadFn]:
    """Register ``fn`` under ``name`` for the lower-case ``extensions`` and an optional sniffer.

    ``claims`` is a content test that wins over the extension (ISMRMRD inside ``.h5``).
    ``headers`` lists every array the file stores without decoding voxels, and ``places`` says where
    its volumes lie.
    """

    def decorate(fn: ReadFn) -> ReadFn:
        if name in _READERS:
            raise ValueError(f"reader {name!r} is already registered")
        for ext in extensions:
            if ext in _BY_EXTENSION:
                raise ValueError(f"extension {ext!r} already belongs to {_BY_EXTENSION[ext]!r}")
        spec = ReaderSpec(
            name,
            fn,
            tuple(extensions),
            sniff,
            claims,
            takes_include,
            headers,
            takes_float_dtype=takes_float_dtype,
            takes_mode=takes_mode,
            places=places,
        )
        _READERS[name] = spec
        _BY_EXTENSION.update(dict.fromkeys(extensions, name))
        if claims is not None:
            _CLAIMANTS.append(spec)
        return fn

    return decorate


def registered_readers() -> dict[str, dict[str, Any]]:
    """``{name: {"extensions": ...}}`` for every registered reader."""
    return {
        n: {"extensions": s.extensions} for n, s in _READERS.items()
    }


def _extension(path: Path) -> str:
    suffixes = [s.lower() for s in path.suffixes]
    if len(suffixes) >= 2 and suffixes[-1] == ".gz":
        return "".join(suffixes[-2:])
    return suffixes[-1] if suffixes else ""


def resolve_reader(path: str | Path) -> ReaderSpec:
    """The reader for ``path``: by extension first, then by content sniffing; else raise."""
    p = Path(path)
    name = None if p.is_dir() else _BY_EXTENSION.get(_extension(p))
    for claimant in _CLAIMANTS:
        if claimant.claims is not None and not p.is_dir() and claimant.claims(p):
            name = claimant.name
            break
    if name is None:
        for spec in _READERS.values():
            if spec.sniff is not None and spec.sniff(p):
                name = spec.name
                break
    if name is None:
        raise ValueError(
            f"no reader for {p} (extension {_extension(p)!r}, content not recognised); "
            f"registered readers: {registered_readers()}"
        )
    return _READERS[name]


def places_reader(path: str | Path) -> PlacesFn | None:
    """The ``places`` of the format of ``path``, None for one without. By extension, else by content."""
    p = Path(path)
    name = None if p.is_dir() else _BY_EXTENSION.get(_extension(p))
    if name is not None:
        return _READERS[name].places
    placed = (s for s in _READERS.values() if s.places is not None)
    return next((s.places for s in placed if s.sniff is not None and s.sniff(p)), None)


def read(
    path: str | Path,
    selector: Selector | Index | int | None = None,
    *,
    out: Tensor | None = None,
) -> RawRecord:
    """Read ``path`` through its registered reader.

    ``out`` must be a CPU tensor of the selection's shape and dtype, laid out as the read without
    it returns (C order; Fortran for NIfTI, CFL and v5 MAT); a reader without that path raises.
    """
    spec = resolve_reader(path)
    if selector is not None and as_selector(selector).include and not spec.takes_include:
        raise ValueError(f"reader {spec.name!r} for {path} takes no include categories")
    if selector is not None and as_selector(selector).float_dtype and not spec.takes_float_dtype:
        raise ValueError(f"reader {spec.name!r} for {path} takes no float_dtype")
    if selector is not None and as_selector(selector).mode and not spec.takes_mode:
        raise ValueError(f"reader {spec.name!r} for {path} takes no mode")
    return spec.read(Path(path), as_selector(selector), out)


def read_headers(path: str | Path) -> tuple[ArrayHeader, ...]:
    """Every array ``path`` stores, read from its header; no voxel is decoded."""
    spec = resolve_reader(path)
    if spec.headers is None:
        raise NotImplementedError(f"reader {spec.name!r} has no header-only path ({path})")
    return spec.headers(Path(path))


def check_out(out: Tensor, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """The NumPy view of ``out`` after checking it can receive ``shape``/``dtype`` in place."""
    if out.device.type != "cpu" or not out.is_contiguous():
        raise ValueError(
            f"out must be a contiguous CPU tensor, got {out.device} contiguous={out.is_contiguous()}"
        )
    view = out.numpy()
    if view.shape != tuple(shape) or view.dtype != dtype:
        raise ValueError(
            f"out is {view.shape} {view.dtype}; the selection is {tuple(shape)} {dtype}"
        )
    return view


def reject_out(name: str, out: Tensor | None) -> None:
    if out is not None:
        raise ValueError(
            f"reader {name!r} cannot decode into a caller buffer; call read() without out="
        )


def as_tensor(array: np.ndarray) -> Tensor:
    """Zero-copy when the array is native-endian, writable and densely laid out (C or Fortran order).

    nibabel hands back Fortran-ordered volumes; torch takes those as they are, so forcing C order
    would transpose-copy every volume for nothing.
    """
    array = np.asarray(array)
    if not array.dtype.isnative:
        # torch has no non-native byte order; big-endian files are swapped on read.
        array = array.astype(array.dtype.newbyteorder("="))
    elif not (array.flags.c_contiguous or array.flags.f_contiguous):
        array = np.ascontiguousarray(array)
    elif not array.flags.writeable:
        array = array.copy()
    return torch.from_numpy(array)


__all__ = [
    "FLOAT_DTYPES",
    "MODES",
    "READ_ATTR_KEYS",
    "ArrayHeader",
    "RawRecord",
    "ReadAttrs",
    "Selector",
    "as_selector",
    "read",
    "read_headers",
    "register_reader",
    "registered_readers",
    "resolve_reader",
    "slice_index_tuple",
]
