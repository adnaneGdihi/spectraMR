"""A ``.pt`` file read by spectramr_io without unpickling code: a whole dict, one mapped tensor,
or one plain entry read from the pickle alone."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.data.readers import native
from spectramr.data.readers.native_support import _RAW16

__all__ = [
    "map_pt_tensor", "pt_tensor_names", "read_pt_dict", "read_pt_entry", "read_pt_tensor",
]  # fmt: skip


def read_pt_dict(path: str | Path, mmap: bool = True) -> dict[str, Any]:
    """``torch.load(path, weights_only=True, mmap=mmap)``; the mapped tensors are read-only views."""
    fn = native._native().map_pt_dict if mmap else native._native().read_pt_dict
    raw = native._call(fn, Path(path))
    out: dict[str, Any] = {}
    with warnings.catch_warnings():
        # The views are read-only by design; every consumer copies its selection out.
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        for key, value in raw.items():
            out[key] = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
    return out


def pt_tensor_names(path: str | Path) -> list[str]:
    """The ``/``-path of every tensor in the file (``""`` for a root tensor), from the pickle alone."""
    return [name for name, *_ in native._call(native._native().list_pt, Path(path))]


def map_pt_tensor(path: str | Path, key: str | None = None) -> torch.Tensor:
    """The tensor at ``key`` (the root tensor when None) as a read-only view of the file mapping.

    float16/bfloat16 come back as their own dtype over the stored bits. Raises ``KeyError`` for an
    absent entry and ``ValueError``/``KeyError`` for one that is not a tensor.
    """
    array, attrs = native._call(native._native().map_pt, Path(path), key)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        tensor = torch.from_numpy(array)
    raw16 = _RAW16.get(attrs["torch_dtype"]) if attrs.get("raw_bits") else None
    return tensor if raw16 is None else tensor.view(raw16)


def read_pt_tensor(path: str | Path, keys: Sequence[str] = ()) -> torch.Tensor:
    """A copy of the file's root tensor, or of the first of ``keys`` its top-level dict holds.

    ``torch.load(path)`` without unpickling code: only that tensor's bytes are read. Raises
    ``KeyError`` naming the file's tensors when it holds neither.
    """
    names = pt_tensor_names(path)
    key = None if "" in names else next((k for k in keys if k in names), "")
    if key == "":
        raise KeyError(f"{path}: no root tensor and none of {list(keys)}; tensors: {names}")
    return map_pt_tensor(path, key).clone()


def read_pt_entry(path: str | Path, key: str) -> Any:
    """The top-level entry ``key`` holding no tensor (a dict, number, string), from the pickle alone."""
    return native._call(native._native().read_pt_meta, Path(path), key)
