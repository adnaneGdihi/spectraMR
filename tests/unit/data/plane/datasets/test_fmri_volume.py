"""Parity of the plane ``FMRIVolumeDataset`` with its owner: per item the same dict keys in order,
``image`` dtype, shape and bytes (bitwise) and the same stamps, for NIfTI volumes of every stored
kind and ``.npy`` volumes, 4-D (a trailing size of one included) and 3-D, with and without
``target_shape``, in every precision mode; the owner's read errors; the plane's refusals."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.collation._same import bits
from tests.unit.data.plane.datasets.test_universal_nifti import _nii

owner_mod = twin(__name__, "spectramr.data.datasets.fmri_volume_dataset")

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.fmri_volume", exc_type=ImportError)

VOLUMES = [
    ("a.nii", np.int16, None),
    ("b.nii.gz", np.int16, (0.5, 2.0)),
    ("c.nii", np.float64, None),
    ("d.nii.gz", np.complex64, None),
    ("e.npy", np.float32, None),
    ("f.npy", np.int16, None),
    ("g.npy", np.float64, None),
]
KW = {"tr_seconds": 2.0, "phase_encode_axis": -1}


def _write(path, shape, dtype, scale, seed) -> None:
    if str(path).endswith(".npy"):
        g = np.random.default_rng(seed)
        np.save(path, (g.standard_normal(shape) * 40 + 60).astype(dtype))
    else:
        _nii(path, shape, dtype, scale, seed)


def _root(tmp_path, shape):
    root = tmp_path / "bold"
    (root / "sub").mkdir(parents=True)
    for n, (name, dtype, scale) in enumerate(VOLUMES):
        _write(root / ("sub" if n % 2 else ".") / name, shape, dtype, scale, n)
    return root


def assert_same_dict(got: dict, want: dict) -> None:
    assert list(got) == list(want)
    g, w = got["image"], want["image"]
    assert (g.dtype, tuple(g.shape)) == (w.dtype, tuple(w.shape))
    assert torch.equal(bits(g), bits(w))
    for k in list(want)[1:]:
        assert type(got[k]) is type(want[k]) and got[k] == want[k], k


def _same(root, **kw):
    want, got = owner_mod.FMRIVolumeDataset(root, **kw), plane_mod.FMRIVolumeDataset(root, **kw)
    assert got.files == want.files and len(got) == len(want) == len(VOLUMES)
    for i in range(-1, len(want)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = want[i]
        assert_same_dict(got[i], w)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize(
    ("shape", "target_shape"),
    [
        ((6, 5, 4, 3), None),
        ((6, 5, 4, 1), None),
        ((6, 5, 4), None),
        ((6, 5, 4, 3), (7, 2, 4, 6)),
        ((5, 6, 3, 4), (2, 9, 1, 4)),
    ],
)
def test_items_match_the_owner(tmp_path, monkeypatch, mode, shape, target_shape):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        _same(_root(tmp_path, shape), target_shape=target_shape, **KW)
    finally:
        configure_precision(PrecisionPlan())


def test_a_complex_npy_raises_the_owners_type_error(tmp_path):
    np.save(tmp_path / "z.npy", np.ones((3, 3, 2, 2), np.complex64))
    with pytest.raises(TypeError) as want:
        owner_mod.FMRIVolumeDataset(tmp_path)[0]
    with pytest.raises(TypeError) as got:
        plane_mod.FMRIVolumeDataset(tmp_path)[0]
    assert str(got.value) == str(want.value)


def test_a_corrupt_volume_raises_the_owners_runtime_error(tmp_path):
    path = _nii(tmp_path / "cut.nii", (6, 5, 4, 3), np.float32, None, 0)
    with open(path, "r+b") as f:
        f.truncate(400)
    prefix = f"fmri_dataset: cannot read volume {path}: "
    for cls in (owner_mod.FMRIVolumeDataset, plane_mod.FMRIVolumeDataset):
        with pytest.raises(RuntimeError) as err:
            cls(tmp_path)[0]
        assert str(err.value).startswith(prefix)


def test_target_shape_on_another_rank_is_refused_by_name(tmp_path):
    np.save(tmp_path / "flat.npy", np.ones((4, 4, 4), np.float32))
    ds = plane_mod.FMRIVolumeDataset(tmp_path, target_shape=(2, 2, 2, 2))
    with pytest.raises(NotImplementedError, match="target_shape on a 3-D volume"):
        ds[0]


def test_an_empty_root_serves_nothing(tmp_path):
    assert len(plane_mod.FMRIVolumeDataset(tmp_path / "absent")) == 0
