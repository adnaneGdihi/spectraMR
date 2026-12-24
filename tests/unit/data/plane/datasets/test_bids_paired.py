"""Parity of the plane ``BidsPairedDataset`` with its owner: per item the same keys in order, image
classes, dtypes, shapes, bytes and affines (bitwise) for 2-D to 4-D NIfTI stored as integers,
floats, scaled integers and complex, ``.nii.gz`` (the owner's index globs no other), in every
precision mode; another format refused by name; the loader's thread count changes nothing."""

from __future__ import annotations

import warnings

import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.unit.data.plane.datasets.test_universal_nifti import FILES, _nii

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.bids_paired", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.bids_paired_dataset")


def _index(root):
    lo, hi = root / "64mT_data", root / "3T_data"
    for n, (_, shape, dtype, scale) in enumerate(FILES):
        for field, seed in ((lo, n), (hi, 10 + n)):
            d = field / f"sub-{n:04d}" / "anat"
            d.mkdir(parents=True)
            _nii(d / f"sub-{n:04d}_T{1 + n % 2}w.nii.gz", shape, dtype, scale, seed)
    return owner_mod.build_bids_paired_index(root, "64mT_data", "3T_data", ("T1w", "T2w"))


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
def test_items_match_the_owner(tmp_path, monkeypatch, mode):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        index = _index(tmp_path)
        want, got = owner_mod.BidsPairedDataset(index), plane_mod.BidsPairedDataset(index)
        assert got.split_records() == want.split_records() and len(got) == len(want) == len(FILES)
        assert len(got.dry_iter()) == len(FILES)
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                w = want[i]
            assert_same_item(got[i], w, exact=True)
    finally:
        configure_precision(PrecisionPlan())


def test_another_format_is_refused_by_name(tmp_path):
    rec = [{"input": "/x/a.mha", "target": "/x/b.nii", "subject": "sub-1", "contrast": "T1w"}]
    with pytest.raises(NotImplementedError, match=r"a '\.mha' file \(only \.nii and \.nii\.gz"):
        plane_mod.BidsPairedDataset(rec)


def test_a_5d_file_raises_value_error_as_the_owner_does(tmp_path):
    files = [_nii(tmp_path / f"{n}.nii.gz", (3, 3, 2, 1, 2), "float32", None, n) for n in (0, 1)]
    rec = [{"input": files[0], "target": files[1], "subject": "sub-1", "contrast": "T1w"}]
    with pytest.raises(ValueError):
        owner_mod.BidsPairedDataset(rec)[0]
    with pytest.raises(ValueError, match="5 or more axes"):
        plane_mod.BidsPairedDataset(rec)[0]


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    got = plane_mod.BidsPairedDataset(_index(tmp_path))
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(plane_mod.BidsPairedDataset(_index(tmp_path)))
