"""Native DICOM reader: equals pydicom's ``pixel_array`` + ``apply_rescale`` for a file and a series."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.readers import read
from spectramr.data.readers.registry import resolve_reader
from tests.unit.data.readers._equality import assert_record_equals
from tests.utils.pydicom_oracle import pyd, require_pydicom

pydicom = require_pydicom()
FileDataset, FileMetaDataset = pyd("pydicom.dataset", "FileDataset", "FileMetaDataset")
(apply_rescale,) = pyd("pydicom.pixels", "apply_rescale")
ExplicitVRLittleEndian, MRImageStorage, generate_uid = pyd(
    "pydicom.uid", "ExplicitVRLittleEndian", "MRImageStorage", "generate_uid"
)

pytestmark = pytest.mark.differential

SERIES = generate_uid()


def _write(
    path, pixels: np.ndarray, instance: int | None, *, z: float = 0.0, slope=2.0, inter=-5.0
):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID, ds.SeriesInstanceUID = (
        MRImageStorage,
        meta.MediaStorageSOPInstanceUID,
        SERIES,
    )
    ds.Modality = "MR"
    if instance is not None:
        ds.InstanceNumber = instance
    ds.Rows, ds.Columns = pixels.shape
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation, ds.SamplesPerPixel = 15, 1, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope, ds.RescaleIntercept = slope, inter
    ds.PixelSpacing = [0.5, 0.75]
    ds.SliceThickness = 3.0
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0.0, 0.0, z]
    ds.PixelData = pixels.astype(np.int16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)
    return path


def _direct(path) -> np.ndarray:
    ds = pydicom.dcmread(str(path))
    return apply_rescale(ds.pixel_array, ds)


def test_single_file_equals_pydicom(tmp_path) -> None:
    pixels = np.random.default_rng(0).integers(-100, 100, (6, 5)).astype(np.int16)
    p = _write(tmp_path / "im.dcm", pixels, 1)
    record = read(p)
    assert_record_equals(record, _direct(p))
    assert record.attrs["spacing"] == (0.5, 0.75, 3.0) and record.attrs["scaling_applied"]
    assert_record_equals(read(p, (slice(1, 3),)), _direct(p)[1:3])


def test_series_is_stacked_by_instance_number(tmp_path) -> None:
    rng = np.random.default_rng(1)
    slices = [rng.integers(-50, 50, (4, 3)).astype(np.int16) for _ in range(3)]
    files = [_write(tmp_path / f"f{9 - i}.dcm", s, i + 1, z=2.0 * i) for i, s in enumerate(slices)]
    expected = np.stack([_direct(f) for f in files])
    assert resolve_reader(tmp_path).name == "dicom"
    record = read(tmp_path)
    assert_record_equals(record, expected)
    assert record.attrs["shape_on_disk"] == (3, 4, 3)
    assert record.attrs["spacing"] == (0.5, 0.75, 2.0)
    assert record.attrs["affine"][2, 2] == 2.0
    assert_record_equals(read(tmp_path, (1,)), expected[1])
    assert_record_equals(read(tmp_path, (slice(0, 2), 0)), expected[:2, 0])


def test_series_without_instance_number_raises(tmp_path) -> None:
    _write(tmp_path / "a.dcm", np.zeros((2, 2), np.int16), 1)
    _write(tmp_path / "b.dcm", np.zeros((2, 2), np.int16), None)
    # Both files sit at z = 0: the reader orders by position and refuses two slices at one.
    with pytest.raises(ValueError, match="share a position"):
        read(tmp_path)


def test_missing_slice_thickness_is_not_invented(tmp_path) -> None:
    p = _write(tmp_path / "im.dcm", np.zeros((3, 3), np.int16), 1)
    ds = pydicom.dcmread(str(p))
    del ds.SliceThickness
    ds.save_as(str(p), enforce_file_format=True)
    record = read(p)
    assert record.attrs["spacing"] == (0.5, 0.75, None) and record.attrs["affine"] is None


def test_native_record_carries_the_frame_and_the_acquisition_parameters(tmp_path) -> None:
    p = _write(tmp_path / "im.dcm", np.zeros((3, 3), np.int16), 1)
    ds = pydicom.dcmread(str(p))
    ds.EchoTime, ds.RepetitionTime = 30.0, 500.0
    ds.save_as(str(p))
    attrs = read(p).attrs
    assert attrs["frame"] == "LPS"
    # Only the parameters the file declares are kept; the reader lists the absent ones as None.
    assert attrs["acquisition"] == {"echo_time": 30.0, "repetition_time": 500.0}
    # A file that declares none of them has no acquisition entry, not seven Nones.
    bare = _write(tmp_path / "bare.dcm", np.zeros((3, 3), np.int16), 1)
    assert "acquisition" not in read(bare).attrs
