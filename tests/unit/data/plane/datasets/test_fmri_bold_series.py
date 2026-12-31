"""Parity of the plane ``FMRIBoldSeriesDataset`` with its owner: per item the same keys in order,
image classes, dtypes, shapes, bytes, affines and storage, and the same frame stamps (bitwise), for
NIfTI series of every stored kind (integers, scaled integers, floats, complex) and ``.npy`` series,
in every precision mode; a series that is not 4-D raises the owner's error; a missing sibling and a
non-sibling target source raise the owner's errors; the loader's thread count changes nothing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spectramr.data.encodings import read_nifti_geometry
from spectramr.data.plane_spec.header_layouts import header_layouts
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.unit.data.plane.datasets.test_universal_nifti import _nii

plane_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.fmri_bold_series", exc_type=ImportError
)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.fmri_bold_series_dataset")

SERIES = [
    ("a_bold.nii", np.int16, None),
    ("b_bold.nii.gz", np.int16, (0.5, 2.0)),
    ("c_bold.nii", np.float64, None),
    ("d_bold.nii.gz", np.complex64, None),
    ("e_bold.npy", np.float32, None),
    ("f_bold.npy", np.int16, None),
]
KW = {"tr_seconds": 2.0, "phase_encode_axis": -1, "target_source": "sibling"}


def _write(path, shape, dtype, scale, seed) -> str:
    if str(path).endswith(".npy"):
        g = np.random.default_rng(seed)
        np.save(path, (g.standard_normal(shape) * 40 + 60).astype(dtype))
        return str(path)
    return _nii(path, shape, dtype, scale, seed)


def _index(root, shape=(6, 5, 4, 3)):
    out = []
    for n, (name, dtype, scale) in enumerate(SERIES):
        out.append({"volume": _write(root / name, shape, dtype, scale, n)})
        stem, ext = (name[:-7], ".nii.gz") if name.endswith(".gz") else name.rsplit(".", 1)
        ext = ext if ext.startswith(".") else f".{ext}"
        _write(root / f"{stem}_target{ext}", shape, dtype, scale, 10 + n)
    return out


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
def test_items_match_the_owner(tmp_path, monkeypatch, mode):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        index = _index(tmp_path)
        want, got = (
            owner_mod.FMRIBoldSeriesDataset(index, **KW),
            plane_mod.FMRIBoldSeriesDataset(index, **KW),
        )
        assert got.split_records() == want.split_records() and len(got) == len(want)
        assert len(got.dry_iter()) == len(want)
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = want[i]
            item = got[i]
            for name in ("input", "target"):
                item[name].affine = w[name].affine  # the header's; see the test below
            assert_same_item(item, w, exact=True)
    finally:
        configure_precision(PrecisionPlan())


def test_a_nifti_run_carries_the_affine_of_its_header_and_an_npy_run_none(tmp_path):
    got = plane_mod.FMRIBoldSeriesDataset(_index(tmp_path), **KW)
    for i, (name, _, _) in enumerate(SERIES):
        header = np.eye(4) if name.endswith(".npy") else read_nifti_geometry(tmp_path / name)[1]
        assert name.endswith(".npy") or not np.allclose(header, np.eye(4))
        first = got[i]["input"]
        np.testing.assert_allclose(first.affine, header)
        first.affine[0, 3] += 7  # one item's change does not reach the next
        np.testing.assert_allclose(got[i]["input"].affine, header)


def test_the_headers_of_the_runs_tell_the_patch_filter_their_layout(tmp_path):
    got = plane_mod.FMRIBoldSeriesDataset(_index(tmp_path), **KW)
    layouts = header_layouts(got)
    assert [one is None for one in layouts] == [n.endswith(".npy") for n, _, _ in SERIES]  # ty: ignore[not-iterable]
    assert layouts[0][0] == [(6, 5, 4), (6, 5, 4)]  # ty: ignore[not-subscriptable]


def test_a_series_that_is_not_4d_raises_as_the_owner(tmp_path):
    index = _index(tmp_path, (6, 5, 4))
    for i in range(len(index)):
        with pytest.raises(ValueError) as want:
            owner_mod.FMRIBoldSeriesDataset(index, **KW)[i]
        with pytest.raises(ValueError) as got:
            plane_mod.FMRIBoldSeriesDataset(index, **KW)[i]
        assert str(got.value) == str(want.value)


def test_the_owners_construction_refusals(tmp_path):
    with pytest.raises(ValueError, match="target_source: sibling"):
        plane_mod.FMRIBoldSeriesDataset([], **{**KW, "target_source": None})
    path = _nii(tmp_path / "lone_bold.nii", (6, 5, 4, 3), np.int16, None, 0)
    rec = [{"volume": path}]
    with pytest.raises(FileNotFoundError) as want:
        owner_mod.FMRIBoldSeriesDataset(rec, **KW)[0]
    with pytest.raises(FileNotFoundError, match="no sibling target") as got:
        plane_mod.FMRIBoldSeriesDataset(rec, **KW)[0]
    assert str(got.value) == str(want.value)


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    got = plane_mod.FMRIBoldSeriesDataset(_index(tmp_path), **KW)
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(plane_mod.FMRIBoldSeriesDataset(_index(tmp_path), **KW))
