"""Slice times from a BIDS sidecar and from a NIfTI header."""

import json
import struct

import numpy as np
import pytest

from spectramr.data.readers.slice_times import SliceTimes, read_slice_times, sidecar_slice_times
from tests.utils import nifti_fixture as nii


@pytest.fixture
def run(tmp_path):
    path = tmp_path / "a_bold.nii.gz"

    def write(**said):
        path.with_name("a_bold.json").write_text(json.dumps(said))
        return str(path)

    read_slice_times.cache_clear()
    return write


def test_the_sidecar_gives_times_axis_and_repetition(run):
    got = read_slice_times(run(SliceTiming=[0, 1, 0.5], RepetitionTime=2), "sidecar", None)
    assert (got.seconds, got.axis, got.tr_s) == ((0.0, 1.0, 0.5), 2, 2.0)


def test_a_reversed_slice_direction_turns_the_list(run):
    path = run(SliceTiming=[0, 1, 0.5], SliceEncodingDirection="j-")
    got = read_slice_times(path, "sidecar", 1)
    assert (got.seconds, got.axis, got.tr_s) == ((0.5, 1.0, 0.0), 1, None)
    with pytest.raises(ValueError, match="contradicts"):
        read_slice_times(path, "sidecar", 2)


@pytest.mark.parametrize(
    ("said", "match"),
    [
        ({}, "no SliceTiming"),
        ({"SliceTiming": [0], "SliceEncodingDirection": "x"}, "Direction 'x'"),
        ({"SliceTiming": []}, "not seconds >= 0"),
        ({"SliceTiming": [0, -1]}, "not seconds >= 0"),
    ],
)
def test_a_sidecar_without_usable_times_is_refused(run, said, match):
    with pytest.raises(ValueError, match=match):
        read_slice_times(run(**said), "sidecar", None)


def test_a_parsed_sidecar_gives_what_its_file_gives(run):
    said = {"SliceTiming": [0, 1, 0.5], "SliceEncodingDirection": "k-", "RepetitionTime": 2}
    assert sidecar_slice_times(said, None, "s") == read_slice_times(run(**said), "sidecar", None)
    with pytest.raises(ValueError, match="here holds no SliceTiming"):
        sidecar_slice_times({}, None, "here")


def test_a_run_of_arrays_has_its_sidecar_beside_it(tmp_path):
    (tmp_path / "a.json").write_text('{"SliceTiming": [0, 1]}')
    assert read_slice_times(str(tmp_path / "a.npy"), "sidecar", None).seconds == (0.0, 1.0)


def test_the_reference_time_is_the_middle_of_the_slice_times():
    assert SliceTimes((0.2, 1.0, 0.4), 2, None).middle_s == pytest.approx(0.6)


def test_a_missing_sidecar_and_an_unknown_source_are_named(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"b\.json"):
        read_slice_times(str(tmp_path / "b.nii"), "sidecar", None)
    with pytest.raises(ValueError, match="'sidecar', 'header'"):
        read_slice_times(str(tmp_path / "b.nii"), "dicom", None)


def test_the_header_gives_the_times_of_its_slice_code(tmp_path):
    path = tmp_path / "c.nii"
    nii.save(nii.Nifti1Image(np.zeros((4, 4, 3, 2), np.float32), np.eye(4)), str(path))
    with pytest.raises(ValueError, match=r"c\.nii"):
        read_slice_times(str(path), "header", None)
    raw = bytearray(path.read_bytes())
    raw[39], raw[122], raw[123] = 3 << 4, 2, 2 | 8  # slices on axis 2, descending, mm and s
    struct.pack_into("<f", raw, 132, 0.5)
    path.write_bytes(raw)
    read_slice_times.cache_clear()
    got = read_slice_times(str(path), "header", None)
    np.testing.assert_allclose(got.seconds, [1.0, 0.5, 0.0])
    assert got.axis == 2
