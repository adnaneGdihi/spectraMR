"""Which names of a sample are one image.

A loader serves one image under several names (``image``, ``kspace`` and ``input`` of a NIfTI
sample) over one storage. A chain copies each name, so the names are read once, before it. Images
that merely hold equal voxels are two images. ``target`` is always its own: it stays the ground
truth when a sample without a target file serves its input there.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.data.plane.compose import Compose

__all__ = ["MetadataHead", "names_of_batch", "names_of_subject", "record_names"]


def _linked(tensors: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Name -> the other names over its storage."""
    groups: dict[tuple, list[str]] = {}
    for name, t in tensors.items():
        if name != "target":
            groups.setdefault((t.data_ptr(), t.shape, t.stride(), t.dtype), []).append(name)
    return {n: tuple(o for o in g if o != n) for g in groups.values() for n in g}


def record_names(subject: Any) -> None:
    """Keep on ``subject`` which of its names are one image, as its loader linked them."""
    subject.one_image = _linked({k: v.data for k, v in subject.items() if hasattr(v, "affine")})


def names_of_subject(subject: Any) -> dict[str, tuple[str, ...]]:
    """What :func:`record_names` kept, or what the storages say now for a step outside a chain."""
    if getattr(subject, "one_image", None) is None:
        record_names(subject)
    return subject.one_image


def names_of_batch(source: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """The same of a collated host batch, whose names share a buffer when they do in every row."""
    return _linked(
        {k: v["data"] for k, v in source.items() if isinstance(v, Mapping) and "data" in v}
    )


class MetadataHead(Compose):
    """The metadata steps that stay on the host before a device chain. They change no voxel, so the
    images go on over the loader's storage, which a Python step makes the chain copy per name."""

    def apply_transform(self, subject: Any) -> Any:
        loaded = {k: v.data for k, v in subject.items() if hasattr(v, "affine")}
        out = super().apply_transform(subject)
        for name, data in loaded.items():
            out[name].set_data(data)
        return out

    _plane_native_apply = apply_transform
