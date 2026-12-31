"""The volumes of a DICOM folder: what the headers say of each, in one pass."""

from __future__ import annotations

import numpy as np
from spectramr_io.testing import dicom

from spectramr.data.plane.datasets.universal import UniversalMRIDataset
from spectramr.data.readers import dicom_volumes
from spectramr.data.readers.headers import read_dicom_elements
from spectramr.data.readers.volume_geometry import volume_places
from tests.unit.data.builders import _dicom_study as made


def _folder(tmp_path):
    one, *others = (
        dicom.write_series(
            tmp_path / f"s{i}", n=3, shape=(5, 6), seed=i, oblique=i == 1, EchoTime=5.0 + i,
            SeriesInstanceUID=f"1.2.{i}",
        )
        for i in range(3)
    )  # fmt: skip
    for other in others:
        made.into(one, other)
    return one


def test_the_headers_state_the_shape_and_place_of_the_item_the_library_serves(tmp_path):
    folder = _folder(tmp_path)
    found = dicom_volumes.dicom_sources(folder)
    records = [{"primary_path": str(folder), "volume": name} for name in found]
    items = UniversalMRIDataset(records, io_strategy="nifti", route="dicom")
    assert len(found) == 3
    for source, item in zip(found.values(), items, strict=True):  # ty: ignore[invalid-argument-type]
        assert (1, *source.shape) == tuple(item["input"].data.shape) == (1, 6, 5, 3)  # ty: ignore[missing-union-attribute]
        np.testing.assert_allclose(source.affine, item["input"].affine, atol=1e-9)  # ty: ignore[missing-union-attribute]
        elements = read_dicom_elements(source.file, ["EchoTime"])  # ty: ignore[invalid-argument-type, missing-union-attribute]
        assert float(elements["EchoTime"]) == source.acquisition["echo_time"]  # ty: ignore[missing-union-attribute]
        assert str(folder) not in repr(source)


def test_a_header_is_read_again_once_the_folder_changes(tmp_path):
    folder = dicom.write_series(tmp_path / "s", n=3, shape=(5, 6))
    (first,) = dicom_volumes.dicom_sources(folder).values()
    first.file.unlink()  # ty: ignore[missing-union-attribute]
    (second,) = dicom_volumes.dicom_sources(folder).values()
    assert (first.shape, second.shape) == ((6, 5, 3), (6, 5, 2))  # ty: ignore[missing-union-attribute]


def test_a_volume_without_a_place_costs_the_others_nothing(tmp_path, monkeypatch):
    folder = _folder(tmp_path)
    scout = dicom.write_series(tmp_path / "scout", n=3, shape=(5, 6), SeriesInstanceUID="1.2.9")
    import pydicom

    last = sorted(scout.iterdir())[-1]
    header = pydicom.dcmread(last)
    header.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]  # not the plane of the other two
    header.save_as(last)
    made.into(folder, scout)
    reads, native = [], dicom_volumes._native()
    spy = type("Spy", (), {"list_dicom": staticmethod(
        lambda path: reads.append(path) or native.list_dicom(path)
    )})  # fmt: skip
    monkeypatch.setattr(dicom_volumes, "_native", lambda: spy)
    places = dicom_volumes.dicom_places(folder)
    lost = [n for n, place in places.items() if place is None]
    assert lost and len(places) - len(lost) == 4  # the scout is two volumes
    reads.clear()
    found = volume_places((str(folder), n) for n in places)
    assert len(reads) == 1 and [k[1] for k, v in found.items() if v is None] == sorted(lost)  # ty: ignore[invalid-argument-type]
