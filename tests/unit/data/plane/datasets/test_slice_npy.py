"""Parity of the plane ``SliceDataset`` with its owner: per item the same keys in order, types,
dtypes, shapes, bytes and affines (bitwise) for float and integer files in every precision mode;
the owner's shape and transform refusals; other formats refused by name; the loader's thread
count changes nothing."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import _same_batch

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.slice_npy", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.slice_dataset")

NAMES = ["sub-0015_FLAIR_slice084", "sub-0002_t1_slice7", "sub-0003_T2w_slicex", "scan_DWI_"]
DTYPES = [np.float32, np.float64, np.float16, np.int16, np.uint8]


def _files(root, dtype) -> list[str]:
    g = np.random.default_rng(0)
    out = []
    for n, name in enumerate(NAMES):
        x = g.standard_normal((2, 6, 5 + n)) * 50
        np.save(root / f"{name}.npy", x.astype(dtype))
        out.append(str(root / f"{name}.npy"))
    return out


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_items_match_the_owner(tmp_path, mode, dtype):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        files = _files(tmp_path, dtype)
        for kw in ({"data_dir": str(tmp_path)}, {"file_list": files[::-1]}):
            want, got = owner_mod.SliceDataset(**kw), plane_mod.SliceDataset(**kw)
            assert got.split_records() == want.split_records() and len(got) == len(want) == 4
            for i in range(len(want)):
                assert_same_item(got[i], want[i], exact=True)
    finally:
        configure_precision(PrecisionPlan())


def test_the_owners_refusals(tmp_path):
    for kw, err in (({}, ValueError), ({"data_dir": str(tmp_path)}, RuntimeError)):
        with pytest.raises(err) as w:
            owner_mod.SliceDataset(**kw)
        with pytest.raises(err) as g:
            plane_mod.SliceDataset(**kw)
        assert str(g.value) == str(w.value)
    for shape in [(3, 4, 4), (2, 4), (5,)]:
        np.save(tmp_path / "sub-1_T1_slice1.npy", np.zeros(shape, np.float32))
        with pytest.raises(ValueError) as w:
            owner_mod.SliceDataset(str(tmp_path))[0]
        with pytest.raises(ValueError) as g:
            plane_mod.SliceDataset(str(tmp_path))[0]
        assert str(g.value) == str(w.value)

    def boom(_):
        raise KeyError("k")

    np.save(tmp_path / "sub-1_T1_slice1.npy", np.zeros((2, 3, 3), np.float32))
    with pytest.raises(RuntimeError) as w:
        owner_mod.SliceDataset(str(tmp_path), transform=boom)[0]
    with pytest.raises(RuntimeError) as g:
        plane_mod.SliceDataset(str(tmp_path), transform=boom)[0]
    assert str(g.value) == str(w.value)


def test_other_formats_are_refused_by_name(tmp_path):
    files = _files(tmp_path, np.float32)
    with pytest.raises(NotImplementedError) as e:
        plane_mod.SliceDataset(file_list=[*files, str(tmp_path / "x.nii.gz")])
    assert str(e.value) == (
        "plane SliceDataset: a '.nii.gz' slice file (only .npy is read) is not ported yet "
        "(data/datasets/slice_dataset.py serves it); see the port table in native/README.md."
    )


@pytest.mark.parametrize("dtype", ["<f4", "<f8", "<i2", "|u1"])
def test_a_fortran_ordered_file_matches_the_owner(tmp_path, dtype):
    x = np.random.default_rng(1).standard_normal((2, 6, 5)) * 50
    np.save(tmp_path / "sub-1_T1_slice1.npy", np.asfortranarray(x.astype(dtype)))
    assert np.load(tmp_path / "sub-1_T1_slice1.npy").flags.f_contiguous
    want = owner_mod.SliceDataset(str(tmp_path))[0]
    got = plane_mod.SliceDataset(str(tmp_path))[0]
    assert_same_item(got, want, exact=True)


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    got = plane_mod.SliceDataset(file_list=_files(tmp_path, np.float32))
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(plane_mod.SliceDataset(file_list=_files(tmp_path, np.float32)))
