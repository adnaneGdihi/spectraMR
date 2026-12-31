"""One scan to the files the loaders read, and the record beside each."""

from __future__ import annotations

import json

import numpy as np
import pytest
from spectramr_io.testing import dicom

from spectramr.data.readers import Selector, read
from spectramr.data.scan_import.convert import (
    ImportOptions,
    import_scan,
    scan_reader,
    scans_in,
    unique_stems,
    volume_names,
)
from tests.unit.data.scan_import import _scans as scans

LAST = ImportOptions(readout_axis="last")


def test_a_raw_scan_becomes_the_kspace_the_loader_reads(tmp_path):
    k = scans.kspace()
    path = scans.write_bruker(tmp_path, k)
    (made,) = import_scan(path, tmp_path / "out", volume_names("s", LAST, "_T1"), LAST)
    assert made.path.name == "s_T1.h5" and made.reader == "bruker"
    np.testing.assert_allclose(
        read(made.path, Selector(key="kspace")).array, k, rtol=1e-5, atol=0.05
    )
    assert read(made.path, Selector(key="mask")).array.tolist() == [1.0] * scans.NY
    record = json.loads((tmp_path / "out" / "s_T1.json").read_text())
    assert record["source"] == str(path) and record["options"]["readout_axis"] == "last"
    assert record["averages"] == 1 and record["phase_lines"] == scans.NY
    first = ImportOptions(readout_axis="first")
    (turned,) = import_scan(path, tmp_path / "out", volume_names("t", first), first)
    want = read(made.path, Selector(key="kspace")).array.swapaxes(-1, -2)
    np.testing.assert_array_equal(read(turned.path, Selector(key="kspace")).array, want)


def test_an_oversampled_readout_needs_a_decision(tmp_path):
    path = scans.write_philips(tmp_path, scans.kspace(), oversampling="2.0000")
    with pytest.raises(ValueError, match="encoded on 16 samples and reconstructed on 8"):
        import_scan(path, tmp_path / "o", str, LAST)
    remove = ImportOptions(readout_axis="last", readout_oversampling="remove")
    (made,) = import_scan(path, tmp_path / "o", str, remove)
    assert read(made.path, Selector(key="kspace")).array.shape == (3, 2, 8, 8)


def test_dicom_is_not_converted_and_the_refusal_says_how_it_is_read(tmp_path):
    series = dicom.write_series(tmp_path / "dicom", n=2, shape=(4, 4))
    with pytest.raises(ValueError, match=r"manifest_build.*dicom_folders.*dataset_type: dicom"):
        import_scan(series, tmp_path / "o", str, LAST)
    assert not (tmp_path / "o").exists()


def test_a_raw_scan_needs_the_readout_axis(tmp_path):
    path = scans.write_bruker(tmp_path, scans.kspace())
    with pytest.raises(ValueError, match="readout_axis"):
        import_scan(path, tmp_path / "o", str, ImportOptions())


def test_a_folder_is_one_scan_or_the_scans_in_it(tmp_path):
    series = dicom.write_series(tmp_path / "dicom", n=2, shape=(4, 4))
    assert scans_in(series) == [series]
    experiment = scans.write_bruker(tmp_path, scans.kspace()).parent
    listed = scans.write_philips(tmp_path, scans.kspace())
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "volume.nii").write_bytes(b"")
    assert scans_in(tmp_path) == sorted([series, experiment, listed])
    assert scan_reader(tmp_path / "volume.nii") is None


def test_scans_of_one_name_are_told_apart_by_their_folders(tmp_path):
    a, b = (tmp_path / s / "7" / "fid" for s in ("one", "two"))
    for p in (a, b):
        p.parent.mkdir(parents=True)
        p.touch()
    assert list(unique_stems([a, b]).values()) == ["one_7_fid", "two_7_fid"]
