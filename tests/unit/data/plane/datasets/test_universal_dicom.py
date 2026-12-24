"""Parity of the plane ``UniversalMRIDataset`` on the ``dicom`` route (``io_strategy="nifti"`` over
DICOM files and series directories) with its owner on the native reader backend: per item the same
keys in order, image classes, dtypes, shapes, bytes, affines and aliasing (bitwise) for series
(raw, rescaled), paired and unpaired, in every precision mode. Where the owner raises (a sliced
series; a single or legacy multi-frame file, which have no affine) the plane raises too, and another
facade format is still refused by name."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import assert_same_item
from tests.unit.data.plane.datasets.test_universal import KW
from tests.utils.pydicom_oracle import require_pydicom

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.universal", exc_type=ImportError)
require_pydicom()
from spectramr_io.testing.dicom import ds, write, write_series  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.universal_dataset")

pytestmark = pytest.mark.differential


@pytest.fixture(autouse=True)
def _native_backend(monkeypatch):

    yield
    configure_precision(PrecisionPlan())


GEOMETRY = {
    "ImageOrientationPatient": [ds(v) for v in (1, 0, 0, 0, 1, 0)],
    "ImagePositionPatient": [ds(v) for v in (-12.5, 3.25, 7.0)],
    "PixelSpacing": [ds(0.9375), ds(0.8)],
}


def _series(root: Path) -> list[str]:
    return [
        str(write_series(root / "a", n=4, shape=(5, 6), seed=1)),
        str(write_series(root / "b", n=4, shape=(5, 6), seed=2, RescaleSlope=ds(0.5))),
    ]


def _kw(paired: bool = False) -> dict:
    return {**KW, "io_strategy": "nifti", "paired_io_strategy": "nifti" if paired else None}


def _pair(recs, paired: bool = False):
    owner = owner_mod.UniversalMRIDataset(recs, **_kw(paired))
    return owner, plane_mod.UniversalMRIDataset(recs, **_kw(paired), route="dicom")


def _nifti(tmp_path) -> str:
    from tests.unit.data.plane.datasets.test_universal_nifti import _nii

    return _nii(tmp_path / "a.nii", (5, 6, 4), np.float32, None, 0)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("paired", [False, True])
def test_items_match_the_owner(tmp_path, mode, paired):
    configure_precision(PrecisionPlan(mode=mode))
    paths = _series(tmp_path)
    recs = [
        {"primary_path": p, "contrast": "T1", **({"target_path": paths[1 - n]} if paired else {})}
        for n, p in enumerate(paths)
    ]
    want, got = _pair(recs, paired)
    assert got._core.family == "dicom_series"
    assert len(got) == len(want) == 2
    for i in range(len(want)):
        assert_same_item(got[i], want[i], exact=True)


def test_a_sliced_series_is_refused_by_the_reader_on_both_paths(tmp_path):
    # NiftiStrategy peeks only a NIfTI header for its rank, so a series directory reaches the
    # reader's selector refusal on the owner's path as on the plane's.
    recs = [{"primary_path": _series(tmp_path)[0], "contrast": "T1", "slice_index": 1}]
    want, got = _pair(recs)
    for side in (want, got):
        with pytest.raises(ValueError, match=r"a DICOM series selector indexes \(slice, row, col\)"):
            side[0]


@pytest.mark.parametrize("frames", [1, 3])
def test_a_file_without_an_affine_is_refused_where_the_owner_raises(tmp_path, frames):
    # The reader gives a single slice or a legacy multi-frame file no affine.
    path = tmp_path / "one.dcm"
    shape = (5, 6) if frames == 1 else (frames, 5, 6)
    data = np.random.default_rng(0).integers(0, 900, shape)
    write(path, data.astype(np.uint16), instance=1, **GEOMETRY)
    want, got = _pair([{"primary_path": str(path), "contrast": "T1"}])
    with pytest.raises(ValueError, match=r"Affine shape must be \(4, 4\)"):
        want[0]
    with pytest.raises(NotImplementedError, match="has no affine"):
        got[0]


DICOM_REFUSED = r"the file '[^']+' under dataset_type='nifti', which reads only \.nii and \.nii\.gz"
NIFTI_REFUSED = r"the NIfTI file '[^']+' under dataset_type='dicom'"


@pytest.mark.parametrize(
    ("route", "files", "refused"),
    [
        ("nifti", ("dicom",), DICOM_REFUSED),
        ("nifti", ("nifti", "dicom"), DICOM_REFUSED),
        ("nifti_paired", ("nifti", "dicom/target"), DICOM_REFUSED),
        ("nifti", ("dicom", "nifti"), DICOM_REFUSED),
        ("dicom", ("nifti",), NIFTI_REFUSED),
        ("dicom", ("dicom", "nifti"), NIFTI_REFUSED),
        ("dicom", ("dicom", "nifti/target"), NIFTI_REFUSED),
    ],
)
def test_a_file_the_routes_kind_does_not_read_is_refused_by_name(tmp_path, route, files, refused):
    # The kind's build check is the one owner of this refusal; the shell no longer repeats it.
    path = {"nifti": _nifti(tmp_path), "dicom": _series(tmp_path)[0]}
    paired = files[-1].endswith("/target")
    if paired:
        target = path[files[1].split("/")[0]]
        recs = [{"primary_path": path[files[0]], "contrast": "T1", "target_path": target}]
    else:
        recs = [{"primary_path": path[f], "contrast": "T1"} for f in files]
    with pytest.raises(NotImplementedError, match=refused):
        plane_mod.UniversalMRIDataset(recs, **_kw(paired), route=route)


def test_a_nifti_pair_header_on_the_dicom_route_is_refused_at_construction(tmp_path):
    from tests.utils import nifti_fixture as nii
    hdr = tmp_path / "pair.hdr"
    nii.save(nii.Nifti1Pair(np.zeros((5, 6), np.float32), np.eye(4)), str(hdr))
    rec = [{"primary_path": str(hdr), "contrast": "T1"}]
    with pytest.raises(NotImplementedError, match=NIFTI_REFUSED):
        plane_mod.UniversalMRIDataset(rec, **_kw(), route="dicom")


def test_an_unknown_route_raises(tmp_path):
    with pytest.raises(ValueError, match="route 'kspace' is not one of"):
        plane_mod.UniversalMRIDataset([], **_kw(), route="kspace")


@pytest.mark.parametrize("dataset_type", ["nifti", "dicom"])
def test_the_shell_and_the_plan_take_the_kind_from_one_route(tmp_path, dataset_type):
    from spectramr.data.plane_spec.build import datasets_section
    from tests.unit.data.plane_spec._settings import make_settings

    path = _nifti(tmp_path) if dataset_type == "nifti" else _series(tmp_path)[0]
    got = plane_mod.UniversalMRIDataset(
        [{"primary_path": path, "contrast": "T1"}], **_kw(), route=dataset_type
    )
    train, _ = datasets_section(make_settings(data__dataset_type=dataset_type))
    assert got._core.family == train["kind"]


def test_another_facade_format_is_still_refused_by_name(tmp_path):
    rec = [{"primary_path": str(tmp_path / "a.mha"), "contrast": "T1"}]
    with pytest.raises(
        NotImplementedError, match=r"the file '[^']+a\.mha' under dataset_type='nifti'"
    ):
        plane_mod.UniversalMRIDataset(rec, **{**KW, "io_strategy": "nifti", "route": "nifti"})
