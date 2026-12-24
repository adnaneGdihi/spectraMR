"""The cluster inspection probes report what the h5py and nibabel reads they replaced reported."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.tools.inspect_cluster_data import inspect_h5, inspect_nifti
from tests.utils.h5py_oracle import h5py


@pytest.mark.differential
def test_inspect_h5_equals_the_h5py_walk(tmp_path) -> None:
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f["kspace"] = np.zeros((3, 2, 4, 5), np.complex64)
        f["reconstruction_rss"] = np.zeros((3, 4, 5), np.float32)
        f.create_group("extra")
        f.attrs["acquisition"] = "AXT2"
        f.attrs["max"] = np.float32(1.5)
    with h5py.File(p, "r") as f:
        keys = list(f.keys())
        shapes = {k: f[k].shape for k in f if hasattr(f[k], "shape")}
        attrs = dict(f.attrs)
    got = inspect_h5(p)
    assert got["keys"] == keys and got["shapes"] == shapes
    assert got["attrs"] == attrs and type(got["attrs"]["max"]) is type(attrs["max"])
    assert "error" in inspect_h5(tmp_path / "missing.h5")


@pytest.mark.differential
def test_inspect_nifti_equals_nibabel(tmp_path) -> None:
    nib = pytest.importorskip("nibabel")
    p = tmp_path / "a.nii.gz"
    affine = np.array([[0.0, 0, 2, -5], [1.5, 0, 0, 3], [0, 2.5, 0, 1], [0, 0, 0, 1]])
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 6, 2), np.float32), affine), str(p))
    img = nib.load(str(p))
    got = inspect_nifti(p)
    assert got["shape"] == img.shape and got["affine"] == img.affine.tolist()
