"""``spectramr infer`` on scanner files: from the YAML through the director to the written output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from spectramr_io.testing import dicom

from spectramr.data.readers import Selector, read
from spectramr.data.readers.dicom_volumes import list_dicom_volumes
from spectramr.data.readers.headers import read_dicom_elements
from spectramr.infrastructure.physics.fft_ops import ifft2c
from tests.unit.data.builders import _dicom_study as made
from tests.unit.data.scan_import import _scans as scans
from tests.unit.pipelines._scan_arms import arm as _arm
from tests.unit.pipelines._scan_arms import infer as _infer
from tests.unit.pipelines._scan_arms import text_of
from tests.utils import nifti_fixture as nii


def _series(tmp_path):
    return dicom.write_series(
        tmp_path / "scan", n=3, shape=(5, 6), oblique=True, PatientID="P7", EchoTime=12.0
    )


def _dicom_to_dicom(tmp_path, device: str) -> None:
    source = _series(tmp_path)
    result = _infer(
        _arm(tmp_path, "dataset_type: dicom\n"), [source], tmp_path / "out", device=device
    )
    (out,) = result["outputs"]
    given, made = read(source), read(out)
    np.testing.assert_allclose(made.attrs["affine"], given.attrs["affine"], atol=1e-5)  # ty: ignore[no-matching-overload]
    np.testing.assert_allclose(made.array, 2.0 * given.array, atol=0.3)
    assert made.attrs["acquisition"]["echo_time"] == 12.0
    first = read_dicom_elements(sorted(Path(out).iterdir())[0], ["PatientID", "ImageType"])
    assert not first["PatientID"] and first["ImageType"][0] == "DERIVED"
    (report,) = result["dicom_series"]
    assert report["files"] == 3 and report["folder"] == out
    (stamp,) = result["imported_inputs"]
    assert report["identity"] == "none" and stamp["reader"] == "dicom"
    assert stamp == {"name": "scan-0001", "reader": "dicom", "volume": "volume"}


def test_a_dicom_folder_becomes_a_dicom_series_in_the_same_place(tmp_path):
    _dicom_to_dicom(tmp_path, "cpu")


@pytest.mark.gpu
def test_a_dicom_folder_becomes_a_dicom_series_on_the_gpu(tmp_path):
    _dicom_to_dicom(tmp_path, "cuda")


def test_a_synthesised_contrast_does_not_claim_the_timing_of_its_input(tmp_path):
    arm = "dataset_type: dicom\ninput_contrast: {name: T1}\ntarget_contrast: {name: T2}\n"
    result = _infer(_arm(tmp_path, arm), [_series(tmp_path)], tmp_path / "out")
    assert "acquisition" not in read(result["outputs"][0]).attrs


def test_a_dicom_folder_can_be_written_as_nifti(tmp_path):
    config = _arm(tmp_path, "dataset_type: dicom\n", "{format: nifti}")
    source = _series(tmp_path)
    result = _infer(config, [source], tmp_path / "out")
    image = nii.load(result["outputs"][0])
    given = read(source)
    np.testing.assert_allclose(
        image.get_fdata()[0], 2.0 * given.array.numpy().transpose(2, 1, 0), rtol=1e-6
    )
    place = np.diag([-1.0, -1.0, 1.0, 1.0]) @ given.attrs["affine"] @ [4, 5, 2, 1]
    np.testing.assert_allclose(image.affine @ [5, 4, 2, 1], place, atol=1e-4)


def test_every_volume_of_a_folder_is_served_when_the_config_says_all(tmp_path):
    one, two = _series(tmp_path), dicom.write_series(tmp_path / "b", n=3, shape=(5, 6), seed=4)
    for f in sorted(two.iterdir()):
        f.rename(one / f"b_{f.name}")
    with pytest.raises(ValueError, match=r"holds 2 volumes.*data.scan_import.volumes"):
        _infer(_arm(tmp_path, "dataset_type: dicom\n"), [one], tmp_path / "o1")
    config = _arm(tmp_path, "dataset_type: dicom\nscan_import: {volumes: all}\n")
    result = _infer(config, [one], tmp_path / "o2")
    assert result["num_volumes"] == 2 and len(result["dicom_series"]) == 2


def test_an_output_folder_that_holds_a_series_is_refused_before_the_model_runs(tmp_path):
    config, source = _arm(tmp_path, "dataset_type: dicom\n"), _series(tmp_path)
    _infer(config, [source], tmp_path / "out")
    with pytest.raises(ValueError, match="already holds DICOM files"):
        _infer(config, [source], tmp_path / "out", predict=lambda x, b: pytest.fail("ran"))


def test_the_output_of_each_volume_lies_where_that_volume_does(tmp_path):
    folder = made.into(
        made.series(tmp_path / "scan", 1, EchoTime=10.0),
        made.series(tmp_path / "far", 2, EchoTime=20.0, oblique=True),
    )
    seen = []

    def predict(x, batch):
        seen.append(str(batch))
        return x

    config = _arm(tmp_path, "dataset_type: dicom\nscan_import: {volumes: all}\n", patch=(10, 8, 1))
    result = _infer(config, [folder], tmp_path / "out", predict)
    given = {v["name"]: read(folder, Selector(key=v["name"])) for v in list_dicom_volumes(folder)}
    assert not np.allclose(*(g.attrs["affine"] for g in given.values()))  # ty: ignore[invalid-argument-type]
    for report, stamp in zip(result["dicom_series"], result["imported_inputs"], strict=True):
        written, source = read(report["folder"]), given[stamp["volume"]]
        np.testing.assert_allclose(written.attrs["affine"], source.attrs["affine"], atol=1e-5)  # ty: ignore[no-matching-overload]
        np.testing.assert_allclose(written.array, source.array, atol=0.3)
    assert not (tmp_path / "out" / "imported_inputs").exists()  # the folder is read where it lies
    said = [*seen, str(result), *(text_of(p) for p in (tmp_path / "out").rglob("*") if p.is_file())]
    assert not {v for v in made.PERSON.values() for text in said if v in text}


RAW = """
dataset_type: kspace
pairing: {contrasts: [T1]}
"""
AXIS = "scan_import: {readout_axis: last, line_order: acquisition}\n"


@pytest.mark.parametrize("vendor", sorted(scans.WRITERS))
def test_a_raw_file_reaches_the_model_as_the_kspace_of_its_object(tmp_path, vendor):
    k = scans.kspace()
    source = scans.WRITERS[vendor](tmp_path, k)
    config = _arm(tmp_path, RAW + AXIS, "{format: h5}", patch=(scans.NY, scans.NX, 1))
    seen = []

    def predict(x, batch):
        seen.append(x)
        return x.abs()

    result = _infer(config, [source], tmp_path / "out", predict)
    served = torch.cat(seen).reshape(scans.SLICES, scans.COILS, scans.NY, scans.NX)
    image = ifft2c(served).abs().numpy()
    want = ifft2c(torch.from_numpy(k)).abs().numpy()
    # The loader scales each volume, so the images agree up to one factor.
    image, want = image / image.max(), want / want.max()
    np.testing.assert_allclose(image, want, atol=2e-3 if vendor == "ge" else 1e-5)
    assert result["imported_inputs"][0]["reader"] == vendor


def test_a_raw_file_that_leaves_something_open_is_refused_by_key(tmp_path):
    source = scans.write_ge(tmp_path, scans.kspace())
    patch = (scans.NY, scans.NX, 1)
    with pytest.raises(ValueError, match=r"data\.scan_import\.readout_axis"):
        _infer(_arm(tmp_path, RAW, "{format: h5}", patch), [source], tmp_path / "o")
    settled = RAW + "scan_import: {readout_axis: last}\n"
    with pytest.raises(ValueError, match=r"data\.scan_import\.line_order"):
        _infer(_arm(tmp_path, settled, "{format: h5}", patch), [source], tmp_path / "o")
    with pytest.raises(ValueError, match=r"whose geometry is not read.*Write h5 or npy"):
        _infer(
            _arm(tmp_path, RAW + AXIS, patch=patch), [source], tmp_path / "o",
            predict=lambda x, b: x.abs(),
        )  # fmt: skip


def test_images_are_not_served_to_a_kspace_arm(tmp_path):
    with pytest.raises(ValueError, match=r"holds images.*'kspace' does not read"):
        _infer(_arm(tmp_path, RAW, "{format: h5}"), [_series(tmp_path)], tmp_path / "o")


def test_an_unknown_scan_import_value_is_refused_at_load(tmp_path):
    for bad in ("{volumes: [], }", "{line_order: linear}", "{readout_axis: x}", "{volume: all}"):
        with pytest.raises(ValueError, match="scan_import"):
            _arm(tmp_path, f"dataset_type: dicom\nscan_import: {bad}\n")


@pytest.mark.parametrize("output", ["{format: nifti}", "{format: dicom}"])
def test_raw_kspace_is_not_written_where_nothing_says_its_place(tmp_path, output):
    source = scans.write_ismrmrd(tmp_path, scans.kspace())
    with pytest.raises(ValueError, match=r"whose geometry is not read.*Write h5 or npy"):
        _infer(_arm(tmp_path, RAW + AXIS, output), [source], tmp_path / "o")
    assert not list(tmp_path.rglob("imported_inputs/*"))


def test_a_source_that_cannot_be_written_stops_before_the_model_runs(tmp_path):
    source = dicom.write_series(
        tmp_path / "scan", n=2, shape=(5, 6), SpecificCharacterSet="ISO 2022 IR 87", PatientName="A"
    )
    arm = _arm(tmp_path, "dataset_type: dicom\n", "{format: dicom, dicom_identity: source}")
    ran = []
    with pytest.raises((ValueError, NotImplementedError), match="character set"):
        _infer(arm, [source], tmp_path / "out", predict=lambda x, b: ran.append(1) or x)
    assert not ran and not list((tmp_path / "out").rglob("*.dcm"))


@pytest.mark.parametrize("output", ["{format: nifti}", "{format: dicom}"])
def test_a_padded_volume_is_not_written_in_the_place_of_its_input(tmp_path, output):
    arm = _arm(tmp_path, "dataset_type: dicom\n", output, patch=(12, 12, 1))
    with pytest.raises(ValueError, match="would not lie where the input does"):
        _infer(arm, [_series(tmp_path)], tmp_path / "out", predict=lambda x, b: pytest.fail("ran"))
