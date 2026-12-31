"""A prediction written as a derived DICOM series and read back by the DICOM reader."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from spectramr_io.testing import dicom
from spectramr_io.write import DICOM_IDENTITY

from spectramr.config.schemas.data import ModeOutputSchema
from spectramr.data.plane.datasets.universal import UniversalMRIDataset
from spectramr.data.plane.writers.dicom_series import (
    MARK,
    refuse_unwritable,
    write_prediction_series,
)
from spectramr.data.plane.writers.output_writer import OutputWriter
from spectramr.data.plane.writers.volume_assembler import VolumeAssembler
from spectramr.data.readers import read
from spectramr.data.readers.dicom_volumes import dicom_sources
from spectramr.data.readers.headers import read_dicom_elements

RAS = np.array([[2.0, 0, 0, -10], [0, 3.0, 0, 5], [0, 0, 4.0, 1], [0, 0, 0, 1]])
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _elements(folder, *names):
    return read_dicom_elements(sorted(folder.iterdir())[0], list(names))


def _volume(seed=0):
    return np.random.default_rng(seed).normal(size=(6, 5, 3)).astype(np.float32)


def test_every_voxel_keeps_its_place_and_value_within_the_reported_error(tmp_path):
    x = _volume()
    report = write_prediction_series(tmp_path / "s", x[None], RAS)
    record = read(tmp_path / "s")
    array, affine = record.array.numpy(), record.attrs["affine"]
    assert report["files"] == 3 and 0 < report["max_error"] <= report["error_bound"]
    to_input = np.linalg.inv(LPS @ RAS)
    for s, r, c in np.ndindex(array.shape):
        i = np.rint(to_input @ affine @ [r, c, s, 1])[:3].astype(int)
        assert abs(array[s, r, c] - x[tuple(i)]) <= report["error_bound"] * 1.001
    # Rows run to the back and columns to the left, as a viewer shows an axial slice.
    assert affine[1, 0] > 0 and affine[0, 1] > 0  # ty: ignore[not-subscriptable]


def test_the_series_is_marked_and_derived(tmp_path):
    write_prediction_series(tmp_path / "s", _volume(), RAS, channel="t1")
    found = _elements(tmp_path / "s", "ImageType", "SeriesDescription", "DerivationDescription")
    assert found["ImageType"][:2] == ["DERIVED", "SECONDARY"]
    assert found["SeriesDescription"] == f"{MARK} t1"
    assert "NOT FOR CLINICAL USE" in found["DerivationDescription"]


def _input(path):
    """The only volume of ``path`` as the loader serves it, and its source."""
    item = UniversalMRIDataset([{"primary_path": str(path)}], io_strategy="nifti", route="dicom")[0]
    (source,) = dicom_sources(path).values()
    return item["input"].data[0].numpy(), item["input"].affine, source


@pytest.mark.parametrize("identity", ["none", "source"])
def test_a_dicom_input_gives_timing_and_the_run_of_its_axes(tmp_path, identity):
    path = dicom.write_series(
        tmp_path / "in", n=3, shape=(5, 6), oblique=True, PatientID="P7", StudyInstanceUID="1.2.9",
        EchoTime=12.0,
    )  # fmt: skip
    array, affine, source = _input(path)
    report = write_prediction_series(
        tmp_path / "out", array, affine, source=source, identity=identity
    )
    assert report["identity"] == identity
    given, made = read(path), read(tmp_path / "out")
    np.testing.assert_allclose(made.attrs["affine"], given.attrs["affine"], atol=1e-6)  # ty: ignore[no-matching-overload]
    np.testing.assert_allclose(made.array, given.array, atol=0.1)
    assert made.attrs["acquisition"]["echo_time"] == 12.0
    assert made.attrs["series_instance_uid"] != given.attrs["series_instance_uid"]
    kept = _elements(tmp_path / "out", "PatientID", "StudyInstanceUID")
    if identity == "source":
        assert kept == {"PatientID": "P7", "StudyInstanceUID": "1.2.9"}
    else:
        assert not kept["PatientID"] and kept["StudyInstanceUID"] != "1.2.9"


def test_the_list_of_copied_elements_is_the_library_s(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.datadict import dictionary_VR

    text = {"DA": "19700102", "TM": "101112", "UI": "1.2.9", "AS": "050Y", "DS": "70"}
    values = {
        k: text.get(dictionary_VR(k), "FFS" if k == "PatientPosition" else "L")
        for k in DICOM_IDENTITY
    }
    values["PatientIdentityRemoved"] = "NO"
    path = dicom.write_series(tmp_path / "in", n=3, shape=(5, 6), **values, InstitutionName="X")
    array, affine, source = _input(path)
    write_prediction_series(tmp_path / "out", array, affine, source=source, identity="source")
    made = pydicom.dcmread(next((tmp_path / "out").iterdir()))
    assert {k: str(made.get(k)) for k in DICOM_IDENTITY} == {k: str(v) for k, v in values.items()}
    assert "InstitutionName" not in made


def _assembler(tmp_path, **output):
    writer = OutputWriter(ModeOutputSchema(format="dicom", **output), tmp_path / "o")
    return writer, VolumeAssembler(writer)


def test_the_configured_writer_makes_one_folder_per_channel(tmp_path):
    channels = [{"name": "t1", "scale": 2.0, "dtype": "int16"}, {"name": "t2"}]
    writer, volumes = _assembler(tmp_path, multi_channel={"enabled": True, "channels": channels})
    x = np.stack([np.round(100 * _volume()), _volume(1)])
    for z in range(3):
        volumes.add("sub", z, x[..., z])
    written = volumes.write_all({"sub": RAS})
    assert [p.name for p in written["sub"]] == ["sub_t1", "sub_t2"]
    assert [r["files"] for r in writer.dicom_reports] == [3, 3]
    assert sorted(np.unique(read(written["sub"][0]).array)) == sorted(np.unique(2 * x[0]))


def test_what_a_series_cannot_hold_is_refused(tmp_path):
    _, volumes = _assembler(tmp_path)
    volumes.add("sub", 0, np.zeros((1, 6, 5), np.float32))
    with pytest.raises(ValueError, match="DICOM output needs the source affine"):
        volumes.write_all({"sub": None})
    with pytest.raises(ValueError, match=r"holds one 3-D volume.*multi_channel"):
        write_prediction_series(tmp_path / "s", np.zeros((2, 6, 5, 3), np.float32), RAS)
    with pytest.raises(ValueError, match="temporal"):
        ModeOutputSchema(format="dicom", temporal={"enabled": True})
    with pytest.raises(ValueError, match="dicom"):
        ModeOutputSchema(format="dcm")  # ty: ignore[invalid-argument-type]


def test_a_trial_series_is_written_under_tmpdir_and_removed_when_it_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    seen, real = [], tempfile.TemporaryDirectory
    monkeypatch.setattr(
        tempfile, "TemporaryDirectory", lambda *a, **k: seen.append(made := real(*a, **k)) or made
    )
    refuse_unwritable(RAS, None, "none")
    sheared = RAS.copy()
    sheared[0, 1] = 2.0
    with pytest.raises(ValueError):
        refuse_unwritable(sheared, None, "none")
    assert [tmp_path in Path(d.name).parents for d in seen] == [True, True]
    assert not list(tmp_path.iterdir())
