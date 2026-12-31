"""Parity of the plane ``UniversalMRIDataset`` on ``io_strategy="nifti"`` (the ``nifti`` and
``nifti_paired`` routes) with its owner: per item the same keys in order, image classes, dtypes,
shapes, bytes, affines and aliasing (bitwise) for 2-D to 4-D files, whole and sliced, stored as
integers, floats, scaled integers and complex, ``.nii`` and ``.nii.gz``, paired and unpaired, in
every precision mode; the target keeps the affine of its file; refusals by name; the loader's thread count changes
nothing."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import KW, _same_batch
from tests.utils import nifti_fixture as nii

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.universal", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.universal_dataset")

AFFINE = np.diag([0.9, 1.1, 2.0, 1.0])
AFFINE[:3, 3] = [-10.0, 4.0, 2.5]
FILES = [
    ("a_T1.nii", (6, 5), np.int16, None),
    ("b_T2.nii.gz", (6, 5, 4), np.float32, None),
    ("c_T1.nii", (6, 5, 4, 3), np.uint16, None),
    ("d_T2.nii.gz", (6, 5, 4), np.int16, (2.5, -1.0)),
    ("e_T1.nii", (6, 5, 4), np.uint8, None),
    ("f_T2.nii", (6, 5, 4, 2), np.float64, None),
    ("g_T1.nii", (6, 5, 4), np.complex64, None),
]


def _nii(path, shape, dtype, scale, seed, affine=AFFINE) -> str:
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape) * 40 + 60
    if np.dtype(dtype).kind == "c":
        x = x + 1j * g.standard_normal(shape)
    img = nii.Nifti1Image(x.astype(dtype), affine)
    if scale is not None:
        img.header.set_slope_inter(*scale)
    nii.save(img, str(path))
    return str(path)


def _records(root, paired: bool, sliced: bool):
    out = []
    for n, (name, shape, dtype, scale) in enumerate(FILES):
        rec = {"primary_path": _nii(root / name, shape, dtype, scale, n), "subject_id": f"s{n % 3}"}
        rec["contrast"] = "T1" if "T1" in name else "T2"
        if paired:
            near = AFFINE + (np.pad(np.full((3, 1), 1e-5), ((0, 1), (3, 0))) if n % 2 else 0.5)
            rec["target_path"] = _nii(root / f"hf_{name}", shape, dtype, scale, 10 + n, near)
        if n == 1:
            rec["pairing_status"] = "unpaired_ulf"
        sizes = 0 if len(shape) == 2 else shape[-1]
        out += [dict(rec, slice_index=k) for k in range(sizes)] if sliced else [rec]
    return out


def _pair(recs, paired: bool, **kw):
    kw = {**KW, "io_strategy": "nifti", "paired_io_strategy": "nifti" if paired else None, **kw}
    route = "nifti_paired" if paired else "nifti"
    return owner_mod.UniversalMRIDataset(recs, **kw), plane_mod.UniversalMRIDataset(
        recs, **kw, route=route
    )


def on_its_own_grid(want, got, rec) -> None:
    """Give the frozen owner's target the affine of its own file: the owner served a target on another
    grid with the affine of the input, and the item keeps that of the file."""
    if want["target"] is want["image"]:
        return
    whole, own = (nii.load(rec[k]).affine for k in ("primary_path", "target_path"))
    window = np.linalg.inv(whole) @ want["image"].affine
    np.testing.assert_allclose(got["target"].affine, own @ window, atol=1e-6)
    want["target"].affine = np.asarray(got["target"].affine)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_items_match_the_owner(tmp_path, monkeypatch, mode, paired, sliced):
    configure_precision(PrecisionPlan(mode=mode))
    try:
        want, got = _pair(_records(tmp_path, paired, sliced), paired)
        assert len(got) == len(want) > 0
        for i in range(len(want)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
                warnings.simplefilter("ignore", UserWarning)
                w = want[i]
            item = got[i]
            if paired:
                on_its_own_grid(w, item, got.index[i])
            assert_same_item(item, w, exact=True)
    finally:
        configure_precision(PrecisionPlan())


def test_the_target_keeps_the_affine_of_its_file(tmp_path):
    records = _records(tmp_path, True, False)
    kw = {**KW, "io_strategy": "nifti", "paired_io_strategy": "nifti", "route": "nifti_paired"}
    got = plane_mod.UniversalMRIDataset(records, **kw)
    for item, record in ((got[0], records[0]), (got[2], records[2]), (got[3], records[3])):
        assert not np.array_equal(item["target"].affine, item["image"].affine)
        assert np.array_equal(item["target"].affine, nii.load(record["target_path"]).affine)


def test_a_slice_of_a_2d_file_raises_as_the_owner_does(tmp_path):
    path = _nii(tmp_path / "a.nii", (6, 5), np.int16, None, 0)
    rec = [{"primary_path": path, "slice_index": 1, "contrast": "T1"}]
    want, got = _pair(rec, False)
    with pytest.raises(ValueError):
        want[0]
    with pytest.raises(ValueError, match="not an image of 2 to 4 axes"):
        got[0]


@pytest.mark.parametrize(
    ("kw", "rec", "what"),
    [
        ({"paired_io_strategy": "fastmri_h5"}, {}, "paired_io_strategy='fastmri_h5'"),
        ({"coil_processing_mode": "rss"}, {}, "coil_processing_mode='rss'"),
        ({"load_sensitivity": True}, {"sensitivity_path": "/x.nii"}, "loading sensitivity_path"),
        ({}, {"primary_path": "/x/a.h5"}, "the file '/x/a.h5' under dataset_type='nifti'"),
    ],
)
def test_what_the_routes_never_pass_is_refused_by_name(tmp_path, kw, rec, what):
    rec = {
        "primary_path": _nii(tmp_path / "a.nii", (6, 5), np.int16, None, 0),
        "contrast": "T1",
        **rec,
    }
    with pytest.raises(NotImplementedError, match=what.replace("(", r"\(")):
        plane_mod.UniversalMRIDataset(
            [rec], **{**KW, "io_strategy": "nifti", "route": "nifti", **kw}
        )


def test_a_5d_file_is_refused_by_name(tmp_path):
    path = _nii(tmp_path / "a.nii", (3, 3, 2, 1, 2), np.float32, None, 0)
    rec = [{"primary_path": path, "contrast": "T1"}]
    got = plane_mod.UniversalMRIDataset(rec, **{**KW, "io_strategy": "nifti", "route": "nifti"})
    with pytest.raises(NotImplementedError, match="a 5-D NIfTI read"):
        got[0]


def test_the_loaders_thread_count_changes_nothing(tmp_path):
    _, got = _pair(_records(tmp_path, True, True), True)
    runs = [list(P.SubjectsLoader(got, batch_size=1, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)
