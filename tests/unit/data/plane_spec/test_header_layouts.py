"""The layouts a dataset's files show, each folder and file read once."""

from __future__ import annotations

from spectramr.data.plane.datasets.slice_volume import SliceVolumeDataset
from spectramr.data.plane.datasets.universal import UniversalMRIDataset
from spectramr.data.plane_spec.header_layouts import header_layouts
from spectramr.data.readers import volume_geometry
from tests.unit.data.builders import _dicom_study as made


def test_a_folder_is_read_once_for_its_layouts_and_once_for_its_windows(tmp_path, monkeypatch):
    folders = [made.two_echoes(tmp_path / f"s{n}" / "T1", n) for n in range(3)]
    records = [{"primary_path": str(f), "volume": v} for v in ("echo1", "echo2") for f in folders]
    base = UniversalMRIDataset(records, io_strategy="nifti", route="dicom")
    reads, real = [], volume_geometry.places_reader

    def spy(path):
        places = real(path)
        return places and (lambda p: reads.append(str(p)) or places(p))

    monkeypatch.setattr(volume_geometry, "places_reader", spy)
    windows = SliceVolumeDataset(base, slice_axis=-1, canonicalize_axes=False)
    assert len(windows) == 6 * made.SLICES and sorted(reads) == sorted(map(str, folders))
    reads.clear()
    assert len(set(map(str, header_layouts(base)))) >= 1  # ty: ignore[invalid-argument-type]
    assert sorted(reads) == sorted(set(reads))
