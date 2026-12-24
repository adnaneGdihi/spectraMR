"""The HDF5 layout for k-space that training reads one slice at a time.

M4Raw ships ``kspace`` as ``(slices, coils, H, W)`` complex64 with chunks of
``(slices, coils, H, 1)`` under gzip level 4. One chunk is one k-space column across
every slice, so reading a single slice decompresses all of the file: measured on
the cluster, 124 ms for one slice against 602 ms for the whole volume, and the same from
node-local disk, so the cost is decoding and not storage.

One chunk per slice makes a slice read touch only its own chunk (0.3 ms uncompressed,
0.4 ms under gzip level 1 with byte shuffle), and the whole-volume read is still
2.7x faster than the released layout. Gzip level 1 with shuffle keeps files at about
three times the released size, against 4.6x for no compression. ``filters="source"``
keeps the source's own filters (M4Raw: gzip 4, no shuffle), about 1.72x the released
size; either way the decoded values are the source's, bit for bit.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from spectramr.data.plane._native import native
from spectramr.data.readers import Selector, containers, read
from spectramr.data.readers.headers import hdf5_walk

SLICE_FILTERS: dict[str, Any] = {"compression": "gzip", "compression_opts": 1, "shuffle": True}


def slice_chunked_kwargs(shape: Sequence[int]) -> dict[str, Any]:
    """``create_dataset`` keywords that store ``shape`` as one chunk per leading-axis slice."""
    if len(shape) < 3:
        raise ValueError(f"k-space of shape {tuple(shape)} has no slice axis to chunk along")
    return {"chunks": (1, *shape[1:]), **SLICE_FILTERS}


#: ``rechunk_file``'s storage choices: the owners' slice filters, or the source's own.
FILTERS = ("slice", "source")


def _storage(info: dict[str, Any], filters: str) -> dict[str, Any]:
    """``create_dataset`` keywords for the dataset ``info`` describes, one chunk per slice."""
    if filters not in FILTERS:
        raise ValueError(f"filters={filters!r}; expected one of {FILTERS}")
    chunked = slice_chunked_kwargs(info["shape"])
    if filters == "slice":
        return chunked
    keys = ("compression", "compression_opts", "shuffle", "fletcher32")
    return {"chunks": chunked["chunks"], **{k: info[k] for k in keys}}


def rechunk_file(source: Path, dest: Path, filters: str = "slice") -> None:
    """Copy ``source`` to ``dest`` with ``kspace`` stored one chunk per slice.

    Everything else is copied untouched, ``reconstruction_*`` images included: unlike a
    derived tree, the values here are identical to the source's. ``filters`` is ``slice``
    (gzip 1 with shuffle) or ``source`` (the source dataset's own filters).
    """
    if not containers.has_member(source, "kspace"):
        raise KeyError(
            f"No 'kspace' dataset in {source}. Available keys: {containers.root_keys(source)}"
        )
    storage = _storage(containers.dataset_info(source, "kspace"), filters)
    if storage.pop("fletcher32", False):
        raise NotImplementedError(
            f"{source}: kspace carries fletcher32, which rewrite_h5 cannot write"
        )
    kspace = read(source, Selector(key="kspace")).array.numpy()
    storage["chunks"] = {"kspace": storage["chunks"]}
    native.rewrite_h5(str(source), str(dest), replace={"kspace": kspace}, **storage)


def _same(x: Any, y: Any) -> bool:
    """Same dtype, shape and bits; object (variable-length) values compare by value."""
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype != y.dtype or x.shape != y.shape:
        return False
    if x.dtype == object:
        return x.tolist() == y.tolist()
    return x.tobytes() == y.tobytes()


def _attrs_differ(where: str, a: dict[str, Any], b: dict[str, Any]) -> str | None:
    if set(a) != set(b):
        return f"{where} attributes {sorted(set(a) ^ set(b))} differ"
    bad = [name for name in sorted(a) if not _same(a[name], b[name])]
    return f"{where} attribute {bad[0]} differs" if bad else None


def _values(path: Path, key: str, info: dict[str, Any]) -> Any:
    """A dataset's values: decoded as stored, or the raw bytes of a string or record dataset."""
    spec = info["dtype"]
    if isinstance(spec, dict) or (isinstance(spec, tuple) and spec[0] != "vlen"):
        return np.frombuffer(containers.read_records(path, key), np.uint8)
    if (isinstance(spec, tuple) and spec[0] == "vlen") or np.dtype(spec).kind == "S":
        return containers.read_string(path, key)
    return read(path, Selector(key=key)).array.numpy()


def _mismatch(source: Path, dest: Path) -> str | None:
    """The first way ``dest`` differs from ``source`` in content, or ``None`` if it does not:
    the member tree and links, every dataset's dtype, shape and bits, and every attribute's value."""
    containers.close_all()  # dest was just rewritten; drop any handle cached on its old bytes
    (members, links), (dest_members, dest_links) = hdf5_walk(source), hdf5_walk(dest)
    names = ([m[0] for m in members], [m[0] for m in dest_members])
    if names[0] != names[1]:
        return f"datasets {sorted(set(names[0]) ^ set(names[1]))} differ"
    if links != dest_links:
        return f"links {sorted(set(links) ^ set(dest_links))} differ"
    attrs = lambda p, n: containers.read_attrs(p, n, arrays=True)  # noqa: E731
    found = _attrs_differ("file", attrs(source, "/"), attrs(dest, "/"))
    for name, kind, _, _ in members:
        if found is None and kind == "dataset":
            a, b = containers.dataset_info(source, name), containers.dataset_info(dest, name)
            if (a["dtype"], a["shape"]) != (b["dtype"], b["shape"]):
                found = f"{name} dtype or shape differ"
            elif not _same(_values(source, name, a), _values(dest, name, b)):
                found = f"{name} values differ"
        found = found or _attrs_differ(name, attrs(source, name), attrs(dest, name))
    return found


def rechunk_split(src_dir: Path, dst_dir: Path, filters: str = "slice") -> list[dict[str, Any]]:
    """Mirror ``src_dir`` into ``dst_dir``, rewriting each ``.h5`` and symlinking the rest.

    Every rewritten file is read back and compared with its source; a difference is
    recorded as ``mismatch: <what>`` rather than raised, so one bad file does not hide
    the others.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for path in sorted(src_dir.iterdir()):
        dest = dst_dir / path.name
        if path.suffix != ".h5":
            dest.symlink_to(path.resolve())
            continue
        rechunk_file(path, dest, filters)
        problem = _mismatch(path, dest)
        records.append(
            {
                "file": path.name,
                "status": "rechunked" if problem is None else f"mismatch: {problem}",
                "source_mb": round(path.stat().st_size / 1e6, 2),
                "stored_mb": round(dest.stat().st_size / 1e6, 2),
            }
        )
    return records
