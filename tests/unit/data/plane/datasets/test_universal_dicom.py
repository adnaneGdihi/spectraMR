"""The plane ``UniversalMRIDataset`` on the ``dicom`` route against pydicom: per item the pixels as
``(x, y, z)`` and their place, for a series and a single file, raw and rescaled, paired and unpaired,
a volume and a slice, in every precision mode. A file of another format is refused by name."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectramr.data.precision import PrecisionPlan, configure_precision
from tests.unit.data.plane.datasets.test_universal import KW
from tests.utils.pydicom_oracle import require_pydicom

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.universal", exc_type=ImportError)
require_pydicom()
from spectramr_io.testing.dicom import ds, write, write_series  # noqa: E402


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


def _dataset(recs, paired: bool = False):
    return plane_mod.UniversalMRIDataset(recs, **_kw(paired), route="dicom")


def _by_pydicom(path: str) -> tuple[np.ndarray, np.ndarray]:
    """``(x, y, z)`` of an axial series and its RAS affine, from each slice's own elements."""
    pydicom = require_pydicom()
    files = [Path(path)] if Path(path).is_file() else list(Path(path).iterdir())
    slices = sorted(
        (pydicom.dcmread(f) for f in files), key=lambda s: float(s.ImagePositionPatient[2])
    )
    x = np.stack([s.pixel_array * float(s.get("RescaleSlope", 1)) for s in slices], -1)
    origin = [float(v) for v in slices[0].ImagePositionPatient]
    dy, dx = (float(v) for v in slices[0].PixelSpacing)
    step = float(slices[1].ImagePositionPatient[2]) - origin[2] if len(slices) > 1 else 3.0
    lps = np.diag([dx, dy, step, 1.0])
    lps[:3, 3] = origin
    return x.transpose(1, 0, 2), np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps


def _nifti(tmp_path) -> str:
    from tests.unit.data.plane.datasets.test_universal_nifti import _nii

    return _nii(tmp_path / "a.nii", (5, 6, 4), np.float32, None, 0)


def _check(image, path: str, z: slice = slice(None)) -> None:
    want, affine = _by_pydicom(path)
    np.testing.assert_allclose(image.data[0].double().numpy(), want[..., z], rtol=1e-3)
    np.testing.assert_allclose(image.affine, affine, atol=1e-6)


@pytest.mark.parametrize("mode", ["single", "double", "half", "header"])
@pytest.mark.parametrize("paired", [False, True])
def test_items_hold_the_voxels_and_the_place_the_files_state(tmp_path, mode, paired):
    configure_precision(PrecisionPlan(mode=mode))
    paths = _series(tmp_path)
    recs = [
        {"primary_path": p, "contrast": "T1", **({"target_path": paths[1 - n]} if paired else {})}
        for n, p in enumerate(paths)
    ]
    got = _dataset(recs, paired)
    assert got._core.family == "dicom_series"
    assert len(got) == 2
    for i, path in enumerate(paths):
        _check(got[i]["input"], path)
        if paired:
            _check(got[i]["target"], paths[1 - i])


def test_a_slice_is_one_of_the_last_axis_with_the_affine_of_its_volume(tmp_path):
    path = _series(tmp_path)[0]
    image = _dataset([{"primary_path": path, "contrast": "T1", "slice_index": 1}])[0]["input"]
    assert image.data.shape == (1, 6, 5, 1)
    _check(image, path, slice(1, 2))


def test_a_single_file_is_a_volume_of_one_slice(tmp_path):
    path = tmp_path / "one.dcm"
    data = np.random.default_rng(0).integers(0, 900, (5, 6)).astype(np.uint16)
    write(path, data, instance=1, **GEOMETRY, SliceThickness=ds(3.0))
    _check(_dataset([{"primary_path": str(path), "contrast": "T1"}])[0]["input"], str(path))


def test_a_file_that_does_not_state_its_place_is_refused(tmp_path):
    path = tmp_path / "one.dcm"
    write(path, np.zeros((5, 6), np.uint16), instance=1)
    with pytest.raises((ValueError, NotImplementedError), match=r"position|orientation|geometry|affine"):
        _dataset([{"primary_path": str(path), "contrast": "T1"}])[0]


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
