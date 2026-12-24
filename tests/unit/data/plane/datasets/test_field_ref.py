"""Parity of the plane ``FieldRefDataset`` with its owner: per item the same keys in order, image
classes, dtypes, shapes, bytes, affines and storage (``target`` a copy of ``input``), bitwise,
for anatomies of every stored kind with a B0 map, a B1 map or both, in every precision mode;
another format refused by name; the loader's thread count changes nothing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.unit.data.plane.datasets.test_universal_nifti import FILES, _nii

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.field_ref", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.field_ref_dataset")

MAPS = [("b0.nii", None), (None, "b1.nii.gz"), ("b0.nii", "b1.nii.gz")]


def _index(root, b0, b1):
    for n, (name, shape, dtype, scale) in enumerate(FILES):
        _nii(root / f"anat_{name}", shape, dtype, scale, n)
    _nii(root / "b0.nii", (6, 5, 4), np.float32, None, 30)
    _nii(root / "b1.nii.gz", (6, 5, 4), np.int16, (0.01, 0.0), 31)
    return owner_mod.build_field_ref_index(root, "anat_*", b0, b1)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize(("b0", "b1"), MAPS)
def test_items_match_the_owner(tmp_path, monkeypatch, mode, b0, b1):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        index = _index(tmp_path, b0, b1)
        want, got = owner_mod.FieldRefDataset(index), plane_mod.FieldRefDataset(index)
        assert got.split_records() == want.split_records() and len(got) == len(want) == len(FILES)
        assert len(got.dry_iter()) == len(FILES)
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                w = want[i]
            assert_same_item(got[i], w, exact=True)
    finally:
        configure_precision(PrecisionPlan())


def test_another_format_is_refused_by_name():
    rec = [{"target": "/x/a.nii", "b0_map": "/x/b0.mha", "b1_map": None}]
    with pytest.raises(NotImplementedError, match=r"a '\.mha' file \(only \.nii and \.nii\.gz"):
        plane_mod.FieldRefDataset(rec)


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    got = plane_mod.FieldRefDataset(_index(tmp_path, "b0.nii", "b1.nii.gz"))
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(plane_mod.FieldRefDataset(_index(tmp_path, *MAPS[-1])))
