"""What the volume steps read of an image: one real volume on its grid."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch

from spectramr.core.native_extension import extension_submodule

__all__ = ["grid_of", "host_affine", "real_volume", "spatial"]

#: Fewest voxels along each axis; a slice or a thin slab does not fix a rotation or a head surface.
_FEWEST = 8


def spatial(user: str) -> Any:
    """``spectramr_io.spatial`` with what the two steps call, or an ImportError naming ``user``."""
    return extension_submodule(user, "spatial", ("Grid", "brain_mask", "register", "resample_to"))


def host_affine(affine: Any) -> np.ndarray:
    """``affine`` as float64 on the host."""
    return np.asarray(torch.as_tensor(affine).cpu(), dtype=np.float64)


def content_digest(*arrays: Any) -> bytes:
    """A 16-byte digest of the values and shapes of ``arrays``, tensors of any device among them."""
    found = hashlib.blake2b(digest_size=16)
    for a in arrays:
        host = a.detach().cpu().contiguous().numpy() if torch.is_tensor(a) else np.asarray(a)
        found.update(repr((host.shape, host.dtype.str)).encode())
        found.update(np.ascontiguousarray(host))
    return found.digest()


def grid_of(user: str, name: str, affine: Any, size: Any, *, fewest: int = _FEWEST) -> Any:
    """The grid of image ``name``; ValueError when it is no volume or its affine says nothing."""
    size, matrix = tuple(int(n) for n in size), host_affine(affine)
    if min(size) < fewest:
        raise ValueError(
            f"{user}: {name!r} has {size} voxels; it needs a whole volume, not slices "
            f"(at least {fewest} along each axis)"
        )
    if np.array_equal(matrix, np.eye(4)):
        raise ValueError(
            f"{user}: {name!r} has the identity affine, so its voxel size and position are "
            "unknown; the loader must serve the affine of the scan"
        )
    return spatial(user).Grid.from_affine(matrix, size)


def real_volume(user: str, name: str, data: Any) -> Any:
    """``(C, X, Y, Z)`` as one real ``(X, Y, Z)``: the channel, or the magnitude over channels."""
    if data.is_complex():
        raise ValueError(f"{user}: {name!r} is complex; it takes magnitude or real channels")
    data = data.float()
    return data[0] if data.shape[0] == 1 else data.norm(dim=0)
