"""What a container file holds, without reading its arrays: members, key tests, attributes, strings.

HDF5 (and ISMRMRD containers, which are HDF5) and ``.npz``, through the Rust probes
(``headers.py``). No handle outlives a call, so a file can be rewritten in place right after a
probe. The members are listed, never chosen: a caller that wants "the first dataset when
``kspace`` is absent" picks from :func:`list_members`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.readers import headers, native
from spectramr.data.readers.registry import resolve_reader

_HDF5_READERS = ("hdf5", "ismrmrd")


@dataclass(frozen=True)
class Member:
    """One member: ``kind`` is ``"group"`` or ``"dataset"`` (``"array"`` in an ``.npz``, named as
    ``NpzFile.files`` names it; shape and dtype None for a member without a plain npy header)."""

    name: str
    kind: str
    shape: tuple[int, ...] | None
    dtype: np.dtype | None


def _format(path: Path) -> str:
    name = resolve_reader(path).name
    if name in _HDF5_READERS:
        return "hdf5"
    if name == "npz":
        return "npz"
    raise NotImplementedError(f"{path} is a {name!r} file, not a container (hdf5, npz)")


def list_members(path: str | Path, group: str = "/") -> tuple[Member, ...]:
    """The members directly under ``group``, in the order h5py (``zipfile``) iterates them."""
    p = Path(path)
    if _format(p) == "npz":
        if group not in ("", "/"):
            raise ValueError(f"an .npz has no groups; got group={group!r}")
        rows = native._call(native._native().npz_members, p)
        return tuple(Member(n, "array", None if s is None else tuple(s), d) for n, s, d in rows)
    return tuple(Member(n, k, tuple(s), d) for n, k, s, d in headers.hdf5_rows(p, group))


def has_member(path: str | Path, key: str) -> bool:
    """``key in file``: an HDF5 group or dataset path, or an ``.npz`` member with or without ``.npy``."""
    p = Path(path)
    if _format(p) == "npz":
        return key.removesuffix(".npy") in {m.name for m in list_members(p)}
    return native._call(native._native().hdf5_contains, p, key)


def read_attrs(path: str | Path, name: str = "/", *, arrays: bool = False) -> dict[str, Any]:
    """``dict(obj.attrs)`` of the HDF5 group or dataset ``name``; the file's root by default.

    A string-array attribute is a list, or h5py's numpy array with ``arrays=True``.
    """
    p = Path(path)
    _format(p)
    return native._call(native._native().hdf5_attrs, p, name, arrays)


def root_keys(path: str | Path) -> list[str]:
    """``list(h5py.File(path).keys())``: the root's groups and datasets in h5py's order."""
    p = Path(path)
    _format(p)
    return native._call(native._native().list_h5_keys, p)


def resolve_key(path: str | Path, preferences: Sequence[str] | None) -> str:
    """The one dataset to read: the lone root key, else the first of ``preferences`` present.

    Raises ``ValueError`` naming every key when several are present and none is preferred.
    """
    p = Path(path)
    _format(p)
    return native._call(native._native().resolve_h5_key, p, list(preferences or ()))


def dataset_info(path: str | Path, name: str) -> dict[str, Any]:
    """Kind, shape, dtype spec, layout, chunks and filters of ``name``; no data is read."""
    p = Path(path)
    _format(p)
    return native._call(native._native().hdf5_info, p, name)


def read_records(path: str | Path, key: str) -> bytes:
    """The stored bytes of a compound, array or fixed-string record dataset, in file order."""
    p = Path(path)
    _format(p)
    return native._call(native._native().hdf5_records, p, key)[2]


def close_all() -> None:
    """Drop every HDF5 handle this process caches, so a file rewritten in place is read anew."""
    native._native().hdf5_close_all()


def read_ismrmrd_header(path: str | Path, attrs: dict[str, Any] | None = None) -> Any:
    """The raw ``ismrmrd_header``: the dataset, else the root attribute, else None.

    ``attrs`` is the root's attributes when the caller already holds them.
    """
    if has_member(path, "ismrmrd_header"):
        return read_string(path, "ismrmrd_header")
    return (read_attrs(path) if attrs is None else attrs).get("ismrmrd_header")


def read_string(path: str | Path, key: str) -> bytes:
    """``f[key][()]`` of a scalar string dataset (``ismrmrd_header``): ``bytes`` (vlen) or ``np.bytes_``."""
    p = Path(path)
    _format(p)
    return native._call(native._native().hdf5_string, p, key)


__all__ = [
    "Member",
    "close_all",
    "dataset_info",
    "has_member",
    "list_members",
    "read_attrs",
    "read_ismrmrd_header",
    "read_records",
    "read_string",
    "resolve_key",
    "root_keys",
]
