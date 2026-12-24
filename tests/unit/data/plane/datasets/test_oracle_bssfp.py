"""Parity of the plane ``OracleBssfpDataset`` with its owner: per item the same keys in order, image
classes, dtypes, shapes, bytes, affines and storage (``target`` a copy of ``input``), bitwise, for
stacks of every stored kind (``[H, W, 2N]``, a singleton axis squeezed, scaled integers, complex)
and 2-D or 3-D B0 maps, in every precision mode; an odd channel axis raises the owner's error;
another format refused by name; the loader's thread count changes nothing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.unit.data.plane.datasets.test_universal_nifti import _nii

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.oracle_bssfp", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.oracle_bssfp_dataset")

STACKS = [
    ("a.nii", (6, 5, 4), np.float32, None),
    ("b.nii.gz", (6, 5, 6), np.int16, (0.5, 2.0)),
    ("c.nii", (6, 5, 4), np.uint8, None),
    ("d.nii", (6, 5, 2), np.complex64, None),
    ("e.nii.gz", (6, 5, 4), np.float64, None),
]


def _index(root, b0_shape=(6, 5)):
    for n, (name, shape, dtype, scale) in enumerate(STACKS):
        _nii(root / f"stack_{name}", shape, dtype, scale, n)
    _nii(root / "b0.nii", b0_shape, np.float32, None, 30)
    return owner_mod.build_oracle_bssfp_index(root, "stack_*", "b0.nii")


def _same(want_ds, got_ds):
    assert got_ds.split_records() == want_ds.split_records() and len(got_ds) == len(want_ds)
    assert len(got_ds.dry_iter()) == len(want_ds)
    for i in range(len(want_ds)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = want_ds[i]
        assert_same_item(got_ds[i], w, exact=True)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("b0_shape", [(6, 5), (6, 5, 1), (6, 5, 3)])
def test_items_match_the_owner(tmp_path, monkeypatch, mode, b0_shape):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        index = _index(tmp_path, b0_shape)
        _same(owner_mod.OracleBssfpDataset(index), plane_mod.OracleBssfpDataset(index))
    finally:
        configure_precision(PrecisionPlan())


@pytest.mark.parametrize("shape", [(6, 5, 3), (6, 5), (6, 5, 2, 2), (6, 5, 1, 4)])
def test_a_stack_that_is_not_h_w_2n_raises_as_the_owner(tmp_path, shape):
    _nii(tmp_path / "stack_x.nii", shape, np.float32, None, 0)
    _nii(tmp_path / "b0.nii", (6, 5), np.float32, None, 1)
    index = owner_mod.build_oracle_bssfp_index(tmp_path, "stack_*", "b0.nii")
    with pytest.raises(ValueError) as want:
        owner_mod.OracleBssfpDataset(index)[0]
    with pytest.raises(ValueError) as got:
        plane_mod.OracleBssfpDataset(index)[0]
    assert str(got.value) == str(want.value)


def test_another_format_is_refused_by_name():
    rec = [{"stack": "/x/a.nii", "b0_map": "/x/b0.mha"}]
    with pytest.raises(NotImplementedError, match=r"a '\.mha' file \(only \.nii and \.nii\.gz"):
        plane_mod.OracleBssfpDataset(rec)


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    got = plane_mod.OracleBssfpDataset(_index(tmp_path))
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(plane_mod.OracleBssfpDataset(_index(tmp_path)))
