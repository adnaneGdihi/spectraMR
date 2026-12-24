"""``NiftiStrategy.load`` reads through the reader facade and returns what nibabel returned before."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from spectramr.data.io_strategies import NiftiStrategy
from tests.utils.nibabel_oracle import nib

pytestmark = pytest.mark.differential


def _oracle_load(path: str, metadata: dict | None = None) -> dict[str, Any]:
    """``NiftiStrategy.load`` as it was before the reader facade (verbatim, comments trimmed)."""
    img = nib.load(path)
    slice_idx = metadata.get("slice_index") if metadata else None
    if slice_idx is not None:
        # A 4-D file slices depth (axis 2) and keeps its channels; lower ranks slice the last axis.
        data = img.dataobj[:, :, slice_idx] if len(img.shape) >= 4 else img.dataobj[..., slice_idx]
    else:
        data = img.get_fdata(dtype=np.float32)
    tensor = torch.from_numpy(np.asanyarray(data)).float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(-1)
    elif tensor.ndim == 3:
        if slice_idx is None:  # noqa: SIM108 - kept as the old code wrote it
            tensor = tensor.unsqueeze(0)
        else:
            tensor = tensor.permute(2, 0, 1).unsqueeze(-1)
    elif tensor.ndim == 4:
        tensor = tensor.permute(3, 0, 1, 2)
    return {
        "data": tensor,
        "affine": np.array(img.affine),
        "metadata": {"shape": tensor.shape, "original_shape": img.shape, "slice_index": slice_idx},
    }


def _volume(kind: str) -> tuple[np.ndarray, tuple[float, float] | None]:
    rng = np.random.default_rng(7)
    if kind == "scaled_int16":
        return rng.integers(-32000, 32000, (11, 9, 6)).astype(np.int16), (0.0123, -45.6)
    if kind == "float32":
        return rng.standard_normal((11, 9, 6)).astype(np.float32), None
    if kind == "float64_4d":
        return rng.standard_normal((7, 6, 5, 3)) * 1e3, None
    if kind == "2d":
        return rng.standard_normal((8, 5)).astype(np.float32), None
    if kind == "uint16":
        return rng.integers(0, 65535, (6, 5, 4)).astype(np.uint16), None
    raise AssertionError(kind)


def _assert_same(new: dict, old: dict) -> None:
    assert new["data"].dtype == old["data"].dtype
    assert torch.equal(new["data"], old["data"])
    assert new["affine"].dtype == old["affine"].dtype and np.array_equal(
        new["affine"], old["affine"]
    )
    assert new["metadata"] == old["metadata"]


KINDS = ["scaled_int16", "float32", "float64_4d", "2d", "uint16"]


# The oracle's slice branch wraps nibabel's read-only array; that warning is the old code's.
@pytest.mark.filterwarnings("ignore:The given NumPy array is not writable")
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize("kind", KINDS)
def test_load_is_bit_identical_to_the_nibabel_oracle(tmp_path, kind, suffix) -> None:
    data, scaling = _volume(kind)
    img = nib.Nifti1Image(data, np.diag([0.8, 1.2, 3.0, 1.0]))
    if scaling:
        img.header.set_slope_inter(*scaling)
    path = str(tmp_path / f"v{suffix}")
    nib.save(img, path)
    _assert_same(NiftiStrategy().load(path), _oracle_load(path))
    if data.ndim >= 3:
        depth = data.shape[2] if data.ndim >= 4 else data.shape[-1]
        for idx in (0, depth - 1):
            meta = {"slice_index": idx}
            _assert_same(
                NiftiStrategy().load(path, metadata=meta), _oracle_load(path, metadata=meta)
            )


def test_big_endian_slice_reads_where_the_old_path_crashed(tmp_path) -> None:
    data = np.random.default_rng(3).standard_normal((6, 5, 4)).astype(np.float32)
    big, native = str(tmp_path / "be.nii"), str(tmp_path / "le.nii")
    nib.save(nib.Nifti1Image(data, np.eye(4), header=nib.Nifti1Header(endianness=">")), big)
    nib.save(nib.Nifti1Image(data, np.eye(4)), native)
    _assert_same(NiftiStrategy().load(big), _oracle_load(big))
    meta = {"slice_index": 1}
    with pytest.raises(ValueError, match="byte order"):
        _oracle_load(big, metadata=meta)
    _assert_same(NiftiStrategy().load(big, metadata=meta), _oracle_load(native, metadata=meta))
