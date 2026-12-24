"""Read an M4Raw k-space volume and write a copy of its file with ``kspace`` replaced.

The owners are ``nex_averaging`` (the registered phase-aligned mean of repetitions) and tests;
the copy is the native ``rewrite_h5`` (h5py ``File.copy`` of every other member).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.h5_kspace_decode import kspace_to_complex64
from spectramr.data.h5_kspace_layout import slice_chunked_kwargs
from spectramr.data.plane._native import native
from spectramr.data.readers import Selector, read

_DERIVED = "reconstruction_"


def read_kspace(path: Path) -> torch.Tensor:
    """``[S, C, H, W]`` complex64 k-space of ``path``, read through the facade."""
    return kspace_to_complex64(read(path, Selector(key="kspace")).array.numpy())


def write_kspace_copy(
    source: Path, dest: Path, kspace: torch.Tensor, attrs: dict[str, Any]
) -> None:
    """Copy ``source`` to ``dest`` with ``kspace`` replaced, stored one chunk per slice.

    ``reconstruction_*`` images (M4Raw ships ``reconstruction_rss``) are dropped, not
    copied: they were reconstructed from the replaced k-space and would contradict it.
    """
    members = {name: dtype for name, _, _, dtype in native.hdf5_members(str(source), "/")}
    dropped = sorted(name for name in members if name.startswith(_DERIVED))
    data = kspace.numpy()
    if not np.issubdtype(members["kspace"], np.complexfloating):
        data = np.stack([data.real, data.imag], axis=-1)
    storage = slice_chunked_kwargs(data.shape)
    native.rewrite_h5(
        str(source),
        str(dest),
        replace={"kspace": data.astype(members["kspace"])},
        drop_prefix=[_DERIVED],
        attrs={**attrs, "dropped_kspace_derived_datasets": dropped},
        **{**storage, "chunks": {"kspace": storage["chunks"]}},
    )
