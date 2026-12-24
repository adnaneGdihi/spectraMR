"""Parity of the plane ``ContrastAwarePairedDataset`` with its owner: per item the same keys in
order, image classes, dtypes, shapes, bytes, affines and storage (bitwise) for NIfTI pairs of every
stored kind, in every precision mode, both directions, with and without unpaired records and the
field-strength pair; the NaN skip lands on the owner's record and gives up as the owner does; the
owner's refusals; another strategy or format refused by name; the loader's thread count changes
nothing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spectramr.data.batch_types import TargetlessSampleError
from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.unit.data.plane.datasets.test_universal_nifti import FILES, _nii
from tests.utils import nifti_fixture as nii

plane_mod = pytest.importorskip(
    "spectramr.data.plane.datasets.contrast_aware", exc_type=ImportError
)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.contrast_aware")

ULF = owner_mod.ContrastConfig(name="ULF", keywords=["64mt"])
HF = owner_mod.ContrastConfig(name="HF", keywords=["3t"])


def _index(root, unpaired: bool = False, nan: tuple[int, ...] = ()):
    out = []
    for n, (name, shape, dtype, scale) in enumerate(FILES):
        rec = {
            "primary_path": _nii(root / f"64mt_{name}", shape, dtype, scale, n),
            "target_path": _nii(root / f"3t_{name}", shape, dtype, scale, 10 + n),
            "subject_id": f"s{n}",
            "input_field": 0.064,
            "metadata": {"field_strength_target": "3T"},
        }
        if n in nan:
            x = np.full(shape, np.nan, np.float32)
            nii.save(nii.Nifti1Image(x, np.eye(4)), rec["primary_path" if n % 2 else "target_path"])
        if n % 3 == 0:
            rec["file_id"] = f"id{n}"
        if unpaired and n == 2:
            rec.pop("target_path")
        out.append(rec)
    return out


def _pair(index, **kw):
    kw = {"input_contrast": ULF, "target_contrast": HF, **kw}
    return owner_mod.ContrastAwarePairedDataset(index, **kw), plane_mod.ContrastAwarePairedDataset(
        index, **kw
    )


def _same(want, got):
    assert len(got) == len(want) and len(got.dry_iter()) == len(want)
    for i in range(len(want)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = want[i]
        assert_same_item(got[i], w, exact=True)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("direction", ["ulf_to_hf", "hf_to_ulf"])
def test_items_match_the_owner(tmp_path, monkeypatch, mode, direction):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        _same(*_pair(_index(tmp_path), bidirectional_mode=direction))
    finally:
        configure_precision(PrecisionPlan())


@pytest.mark.parametrize("expose", [False, True])
def test_unpaired_records_and_the_field_strength_pair(tmp_path, expose):
    index = _index(tmp_path, unpaired=True)
    _same(*_pair(index, allow_unpaired=True, expose_field_strength_pair=expose))
    with pytest.raises(TargetlessSampleError):
        plane_mod.ContrastAwarePairedDataset(index, ULF, HF)[2]


@pytest.mark.parametrize("skip", [True, False])
def test_the_nan_skip_lands_on_the_owners_record(tmp_path, skip):
    _same(*_pair(_index(tmp_path, nan=(1, 2, 4)), skip_nan_samples=skip))


def test_the_nan_skip_gives_up_as_the_owner(tmp_path):
    want, got = _pair(_index(tmp_path, nan=tuple(range(len(FILES)))), max_skip_attempts=3)
    with pytest.raises(RuntimeError, match="after 3 attempts") as w:
        want[0]
    with pytest.raises(RuntimeError) as g:
        got[0]
    assert str(g.value) == str(w.value)


def test_the_owners_refusals_and_what_is_refused_by_name(tmp_path):
    for mode, err in (("auto", ValueError), ("hf_to_hf", NotImplementedError)):
        with pytest.raises(err):
            plane_mod.ContrastAwarePairedDataset([], ULF, HF, bidirectional_mode=mode)
    with pytest.raises(NotImplementedError, match="io_strategy='fastmri_h5'"):
        plane_mod.ContrastAwarePairedDataset([], ULF, HF, io_strategy="fastmri_h5")
    rec = [{"primary_path": "/x/a.nii", "target_path": "/x/b.mha"}]
    with pytest.raises(NotImplementedError, match=r"a '\.mha' file \(only \.nii and \.nii\.gz"):
        plane_mod.ContrastAwarePairedDataset(rec, ULF, HF)


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    _, got = _pair(_index(tmp_path, nan=(3,)))
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


def test_the_transform_runs_on_a_private_item(tmp_path):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    assert_runs_on_a_private_item(_pair(_index(tmp_path))[1])
