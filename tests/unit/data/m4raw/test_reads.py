"""``_read_kspace_shape``: the native header probe equals the h5py probe it replaced."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.m4raw.reads import _read_kspace_shape
from tests.utils.h5py_oracle import h5py


def _old(path):
    try:
        with h5py.File(str(path), "r") as f:
            ds = f.get("kspace")
            if not isinstance(ds, h5py.Dataset):
                return None
            shape = tuple(int(d) for d in ds.shape)
            is_complex = np.issubdtype(ds.dtype, np.complexfloating)
    except (OSError, KeyError, ValueError, TypeError):
        return None
    if not is_complex and shape and shape[-1] == 2:
        shape = shape[:-1]
    return shape if len(shape) >= 2 else None


@pytest.mark.differential
@pytest.mark.parametrize(
    "stored",
    [
        np.zeros((3, 4, 8, 6), np.complex64),
        np.zeros((3, 4, 8, 6), np.complex128),
        np.zeros((3, 4, 8, 6, 2), np.float32),
        np.zeros((3, 4, 8, 2), np.int16),
        np.zeros((5,), np.complex64),
        np.zeros((5, 2), np.float32),
    ],
    ids=["c64", "c128", "pair", "int16_pair", "1d", "pair_to_1d"],
)
def test_shape_equals_the_h5py_probe(tmp_path, stored) -> None:
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f["kspace"] = stored
    assert _read_kspace_shape(p) == _old(p)


@pytest.mark.differential
@pytest.mark.parametrize("layout", ["missing_file", "garbage", "no_kspace", "group"])
def test_unreadable_or_absent_is_none_as_before(tmp_path, layout) -> None:
    p = tmp_path / "a.h5"
    if layout == "garbage":
        p.write_bytes(b"not an hdf5 file" * 4)
    elif layout == "no_kspace":
        with h5py.File(p, "w") as f:
            f["other"] = np.zeros(3)
    elif layout == "group":
        with h5py.File(p, "w") as f:
            f.create_group("kspace")
    assert _old(p) is None
    assert _read_kspace_shape(p) is None


@pytest.mark.differential
def test_the_probe_keeps_no_handle_so_the_file_can_be_rewritten(tmp_path) -> None:
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f["kspace"] = np.zeros((2, 3, 4), np.complex64)
    assert _read_kspace_shape(p) == (2, 3, 4)
    with h5py.File(p, "w") as f:
        f["kspace"] = np.zeros((5, 3, 4), np.complex64)
    assert _read_kspace_shape(p) == (5, 3, 4)
