"""The inference index: the crate writes a manifest v1 of the inputs under the type's profile."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spectramr.data.index.inference_manifest import (
    INFERENCE_ROUTES,
    Route,
    contrast_of,
    source_affine,
    write_inference_manifest,
)
from spectramr.data.index.manifest_v1 import read_v1
from tests.unit.data.builders import _dicom_study as made
from tests.utils import h5_fixture as h5fx


@pytest.fixture(scope="module")
def arm():
    from tests.fixtures.self_supervised_batches import load_arm

    return load_arm("ei_multicoil_m4raw_r4")


def _config(arm, dataset_type: str, contrasts=("T1",)):
    pairing = arm.data.pairing.model_copy(update={"contrasts": list(contrasts) or None})
    data = arm.data.model_copy(update={"dataset_type": dataset_type, "pairing": pairing})
    return arm.model_copy(update={"data": data})


def _h5(path: Path, affine: np.ndarray | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5fx.File(path, "w") as f:
        f.create_dataset("kspace", data=np.zeros((1, 4, 8, 8), np.complex64))
        if affine is not None:
            f.create_dataset("affine", data=affine)
    return path


def test_m4raw_inputs_are_written_relative_to_their_common_directory(arm, tmp_path):
    inputs = [
        _h5(tmp_path / "in" / d / f"2022061001_T1{i:02d}.h5") for d, i in (("a", 1), ("b", 2))
    ]
    out = write_inference_manifest(_config(arm, "m4raw"), inputs, tmp_path / "index.json")
    assert out.inputs == [p.resolve() for p in inputs]
    doc = json.loads(out.path.read_text())
    assert doc["dataset"]["kind"] == "m4raw_data_slicechunked"
    assert doc["data_root"] == str((tmp_path / "in").resolve())
    assert [r["path"] for r in doc["records"]] == ["a/2022061001_T101.h5", "b/2022061001_T102.h5"]
    read = read_v1(out.path, knob="data.source.index_path").records
    assert [r["primary_path"] for r in read] == [str(p.resolve()) for p in inputs]
    assert {(r["subject_id"], r["contrast"], r["repetition"]) for r in read} == {
        ("2022061001", "T1", "01"),
        ("2022061001", "T1", "02"),
    }


@pytest.mark.parametrize("dataset_type", ["kspace", "image"])
def test_kspace_and_image_inputs_are_written_as_brain_fastmri(arm, tmp_path, dataset_type):
    inp = _h5(tmp_path / "file_brain_AXT2_200_6002452.h5")
    cfg = _config(arm, dataset_type, contrasts=("AXT1", "AXT2"))
    out = write_inference_manifest(cfg, [inp], tmp_path / "index.json")
    (rec,) = read_v1(out.path, knob="data.source.index_path").records
    assert json.loads(out.path.read_text())["dataset"]["kind"] == "brain_fastmri"
    assert (rec["subject_id"], rec["contrast"]) == (inp.stem, "AXT2")


def test_the_route_table_names_the_routes():
    assert {t: r.profile for t, r in INFERENCE_ROUTES.items()} == {
        "m4raw": "m4raw_data_slicechunked",
        "kspace": "brain_fastmri",
        "image": "brain_fastmri",
        "nifti_paired": "flat_nifti",
        "dicom": "dicom_folders",
    }


def test_nifti_inputs_are_written_under_the_input_contrast(arm, tmp_path):
    inp = tmp_path / "sub1_scan.nii.gz"
    inp.write_bytes(b"")
    cfg = _config(arm, "nifti_paired", contrasts=())
    cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={"input_contrast": None})})
    out = write_inference_manifest(cfg, [inp], tmp_path / "index.json")
    (rec,) = read_v1(out.path, knob="data.source.index_path").records
    assert (rec["subject_id"], rec["contrast"]) == ("sub1_scan", "image")


def test_a_type_added_to_the_one_route_table_is_routed(arm, tmp_path, monkeypatch):
    # Planted: a profile with no identity reader once raised KeyError past the named refusal.
    monkeypatch.setitem(
        INFERENCE_ROUTES, "nifti", Route("brain_fastmri", lambda p: {"subject_id": "planted"})
    )
    inp = _h5(tmp_path / "a_T1.h5")
    out = write_inference_manifest(_config(arm, "nifti"), [inp], tmp_path / "i.json")
    (rec,) = read_v1(out.path, knob="data.source.index_path").records
    assert rec["subject_id"] == "planted"


@pytest.mark.parametrize("dataset_type", ["nifti", "bids_paired"])
def test_unknown_route_raises_naming_the_type(arm, tmp_path, dataset_type):
    inp = _h5(tmp_path / "a_T1.h5")
    with pytest.raises(ValueError, match=dataset_type):
        write_inference_manifest(_config(arm, dataset_type), [inp], tmp_path / "i.json")
    assert not (tmp_path / "i.json").exists()


def test_an_arm_that_declares_no_contrast_is_refused(arm, tmp_path):
    inp = _h5(tmp_path / "2022061001_T101.h5")
    with pytest.raises(ValueError, match=r"data\.pairing\.contrasts"):
        write_inference_manifest(_config(arm, "m4raw", contrasts=()), [inp], tmp_path / "i.json")


def test_an_input_naming_no_declared_contrast_is_refused(arm, tmp_path):
    inp = _h5(tmp_path / "2022061001_FLAIR01.h5")
    with pytest.raises(ValueError, match="exactly one declared contrast"):
        write_inference_manifest(_config(arm, "m4raw"), [inp], tmp_path / "i.json")


def test_the_longest_declared_contrast_wins_and_a_tie_is_refused():
    assert contrast_of(Path("file_brain_AXT1POST_1.h5"), ["T1", "AXT1POST"]) == "AXT1POST"
    with pytest.raises(ValueError, match="exactly one"):
        contrast_of(Path("x_T1_T2.h5"), ["T1", "T2"])


def test_nifti_input_on_the_h5_route_raises(arm, tmp_path):
    inp = tmp_path / "a_T1.nii.gz"
    inp.write_bytes(b"")
    with pytest.raises(ValueError, match=r"\.h5"):
        write_inference_manifest(_config(arm, "m4raw"), [inp], tmp_path / "i.json")


def test_a_missing_input_raises(arm, tmp_path):
    with pytest.raises(FileNotFoundError):
        write_inference_manifest(_config(arm, "m4raw"), [tmp_path / "x_T1.h5"], tmp_path / "i.json")


def test_source_affine_reads_an_affine_dataset_or_none(tmp_path):
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    assert np.allclose(source_affine(_h5(tmp_path / "a.h5", affine)), affine)
    assert source_affine(_h5(tmp_path / "b.h5")) is None


def test_source_affine_reads_a_nifti_affine(tmp_path):
    from tests.utils import nifti_fixture as nii

    affine = np.diag([1.5, 1.5, 4.0, 1.0])
    path = tmp_path / "v.nii.gz"
    nii.Nifti1Image(np.zeros((4, 4, 2), np.float32), affine).to_filename(str(path))
    assert np.allclose(source_affine(path), affine)


def test_dicom_inputs_name_their_volume_and_give_its_affine(arm, tmp_path):
    folder = made.two_echoes(tmp_path / "sub" / "T1", 1)
    config = _config(arm, "dicom")
    out = tmp_path / "i.json"
    index = write_inference_manifest(config, [folder, folder], out, ["echo1", "echo2"])
    assert index.served == {(str(folder), "echo1"), (str(folder), "echo2")}
    records = read_v1(out, knob="data.source.index_path").records
    assert [r["volume"] for r in records] == ["echo1", "echo2"]
    assert index.read_as == "dicom"


def test_the_inputs_can_be_of_another_type_than_the_arm(arm, tmp_path):
    folder = made.series(tmp_path / "sub" / "T1", 1)
    config = _config(arm, "nifti_paired")
    index = write_inference_manifest(config, [folder], tmp_path / "i.json", [None], "dicom")
    assert index.read_as == "dicom"
    with pytest.raises(ValueError):
        write_inference_manifest(config, [folder], tmp_path / "j.json", [None])


def test_a_folder_without_a_dicom_file_is_refused(arm, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="reads DICOM inputs only"):
        write_inference_manifest(_config(arm, "dicom"), [tmp_path / "empty"], tmp_path / "i")
