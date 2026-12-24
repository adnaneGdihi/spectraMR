"""The ``datasets`` golden inputs give the owner's items on the plane: bitwise per item (keys in
order, image classes, dtypes, shapes, bytes, affines, aliasing) for the file-backed sources in
every precision mode, and the parity files' contract for the generated ones. Bucket C."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import tests.unit.data.plane._golden_ds_files as F
import tests.unit.data.plane._golden_ds_synth as S
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane._golden_ds_common import MODES, precision


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def same_item(got, want) -> None:
    assert list(got.keys()) == list(want.keys())
    for k, w in want.items():
        g = got[k]
        if hasattr(w, "affine"):
            assert type(g).__name__ == type(w).__name__, k
            assert (g.data.dtype, tuple(g.data.shape)) == (w.data.dtype, tuple(w.data.shape)), k
            assert torch.equal(_bits(g.data), _bits(w.data)), f"{k}: values differ"
            assert np.array_equal(np.asarray(g.affine), np.asarray(w.affine)), k
        elif isinstance(w, torch.Tensor):
            assert (g.dtype, tuple(g.shape)) == (w.dtype, tuple(w.shape)) and torch.equal(
                _bits(g), _bits(w)
            ), k
        else:
            assert type(g) is type(w) and g == w, k
    images = [k for k, v in want.items() if hasattr(v, "affine")]
    for a in images:
        for b in images:
            shared = want[a].data.data_ptr() == want[b].data.data_ptr()
            assert (got[a].data.data_ptr() == got[b].data.data_ptr()) == shared, (a, b)
            assert (got[a] is got[b]) == (want[a] is want[b]), (a, b)


def _same_dataset(got, want, n: int) -> None:
    assert got.split_records() == want.split_records() and len(got) == len(want) == n
    for i in range(n):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            w = want[i]
        same_item(got[i], w)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", F.NPY_DTYPES)
def test_slice_npy(mode, dtype):
    owner = twin(__name__, "spectramr.data.datasets.slice_dataset")
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        files = F.npy_files(root, dtype)
        for kw in F.npy_kwargs(root, files):
            _same_dataset(SliceDataset(**kw), owner.SliceDataset(**kw), 4)


@pytest.mark.parametrize("dt", F.NPY_FORTRAN)
def test_slice_npy_fortran(dt):
    owner = twin(__name__, "spectramr.data.datasets.slice_dataset")
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    with tempfile.TemporaryDirectory() as root:
        x = np.random.default_rng(1).standard_normal((2, 6, 5)) * 50
        np.save(Path(root) / "sub-1_T1_slice1.npy", np.asfortranarray(x.astype(dt)))
        same_item(SliceDataset(root)[0], owner.SliceDataset(root)[0])


def test_slice_npy_refusals():
    owner = twin(__name__, "spectramr.data.datasets.slice_dataset")
    from spectramr.data.plane.datasets.slice_npy import SliceDataset

    def same(fn_owner, fn_plane):
        with pytest.raises(Exception) as w:
            fn_owner()
        with pytest.raises(type(w.value)) as g:
            fn_plane()
        assert str(g.value) == str(w.value)

    with tempfile.TemporaryDirectory() as root:
        same(lambda: owner.SliceDataset(), lambda: SliceDataset())
        same(lambda: owner.SliceDataset(root), lambda: SliceDataset(root))
        for shape in F.NPY_BAD_SHAPES:
            np.save(Path(root) / "sub-1_T1_slice1.npy", np.zeros(shape, np.float32))
            same(lambda: owner.SliceDataset(root)[0], lambda: SliceDataset(root)[0])
        np.save(Path(root) / "sub-1_T1_slice1.npy", np.zeros((2, 3, 3), np.float32))
        same(lambda: owner.SliceDataset(root, transform=F.boom)[0],
             lambda: SliceDataset(root, transform=F.boom)[0])  # fmt: skip


@pytest.mark.differential
def test_png_and_bids_records_are_the_owners_index():
    bids = twin(__name__, "spectramr.data.datasets.bids_paired_dataset")
    png = twin(__name__, "spectramr.data.datasets.png_paired_dataset")

    with tempfile.TemporaryDirectory() as root:
        assert F.png_tree(root) == png.build_png_paired_index(root, lesion_dir="Lesion_map")
    with tempfile.TemporaryDirectory() as root:
        records = F.bids_tree(root)
        assert records == bids.build_bids_paired_index(root, "64mT_data", "3T_data", ("T1w", "T2w"))


@pytest.mark.differential
@pytest.mark.parametrize("mode", MODES)
def test_png_paired(mode, monkeypatch):
    owner = twin(__name__, "spectramr.data.datasets.png_paired_dataset")
    from spectramr.data.plane.datasets.png_paired import PngPairedDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        records = F.png_tree(root)
        _same_dataset(PngPairedDataset(records), owner.PngPairedDataset(records), 5)


@pytest.mark.parametrize("mode", MODES)
def test_bids_paired(mode, monkeypatch):
    owner = twin(__name__, "spectramr.data.datasets.bids_paired_dataset")
    from spectramr.data.plane.datasets.bids_paired import BidsPairedDataset

    with tempfile.TemporaryDirectory() as root, precision(mode):
        records = F.bids_tree(root)
        _same_dataset(BidsPairedDataset(records), owner.BidsPairedDataset(records), 7)


def _contract(p, o, shape, dtype=torch.float32) -> None:
    assert list(p.keys()) == list(o.keys()) == ["input", "target", "mri", "file_id"]
    assert p["file_id"] == o["file_id"]
    for k in ("input", "target", "mri"):
        assert p[k].data.shape == o[k].data.shape == shape
        assert p[k].data.dtype == o[k].data.dtype == dtype
        assert np.array_equal(p[k].affine, o[k].affine)
    assert p["mri"] is not p["target"] and p["mri"].data.data_ptr() == p["target"].data.data_ptr()


def test_darcy_contract_and_the_owners_solve():
    owner = twin(__name__, "spectramr.data.datasets.pde_synthetic")
    from spectramr.data.plane.datasets import darcy

    want = owner.DarcyDataset(n_samples=2, resolution=12, **S.SEEDS)
    got = darcy.make_pde_dataset("darcy_2d", 2, 12, length_scale=0.2, **S.SEEDS)
    for i in range(2):
        _contract(got[i], want[i], (1, 12, 12, 1))
        a, u = got[i]["input"].data[0, ..., 0].numpy(), got[i]["target"].data[0, ..., 0].numpy()
        assert np.allclose(u, owner._darcy_solve(a), rtol=1e-5, atol=1e-7)


def test_burgers_contract():
    owner = twin(__name__, "spectramr.data.datasets.pde_synthetic")
    from spectramr.data.plane.datasets.burgers import BurgersDataset

    want = owner.BurgersDataset(n_samples=3, resolution=32, **S.SEEDS)
    got = BurgersDataset(n_samples=3, resolution=32, **S.SEEDS)
    for i in range(3):
        _contract(got[i], want[i], (1, 32, 1, 1))
