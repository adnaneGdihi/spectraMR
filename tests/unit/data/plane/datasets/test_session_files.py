"""Items of session files."""

from __future__ import annotations

import dataclasses

import pytest
import torch

import spectramr.data.session_slots as session_slots_module
from spectramr.data.plane.datasets.session_files import SessionFileDataset, find_session_files
from spectramr.data.session_file import write_session_file
from spectramr.data.session_slots import session_slots
from tests.unit.data._session_files import NAMES, SIDE, SLICES, maps, record, scan, tiny_arm


@pytest.fixture(scope="module")
def slots():
    return session_slots(tiny_arm().data)


def _dataset(tmp_path, slots, *records, allow_missing=False) -> SessionFileDataset:
    paths = [write_session_file(tmp_path / f"{i}.h5", r) for i, r in enumerate(records)]
    return SessionFileDataset(paths, slots, allow_missing=allow_missing)


def test_a_measured_session_is_scaled_and_marked(tmp_path, slots) -> None:
    dataset = _dataset(tmp_path, slots, record())
    assert len(dataset) == 2 and dataset.provenance() == {"people": 1, "files": 1, "slices": 2}
    item = dataset[1]
    assert item["contrast_kspace"].shape == (4, 2, SIDE, SIDE)
    assert item["observed_contrasts"].amax() == pytest.approx(1 / 1.5, rel=1e-5)
    assert item["scale"] == pytest.approx(150, rel=0.5)
    assert item["free_contrast_gain"] and "contrast_present" not in item
    assert not item["has_reference_contrasts"] and not item["has_t1_ms"]
    assert item["acquisition_vector"].shape == (4, 12)
    assert '"noise_sd": "estimated"' in item["value_sources"]


def test_a_missing_contrast_is_flagged_or_refused(tmp_path, slots) -> None:
    given = record(("t1w", "t2w"))
    dataset = _dataset(tmp_path, slots, given, record(subject="p2"), allow_missing=True)
    item = dataset[0]
    assert item["contrast_present"].tolist() == [1, 0, 1, 0]
    assert not item["contrast_kspace"][1].any() and not item["acquisition_vector"][1].any()
    assert [bool(r) for r in item["acquisition_params"]] == [True] * len(NAMES)
    assert dataset[2]["contrast_present"].tolist() == [1, 1, 1, 1]
    with pytest.raises(ValueError, match="cannot be told that a contrast is missing"):
        SessionFileDataset([dataset.files[0].path], slots, allow_missing=False)


def test_coil_maps_are_estimated_only_when_the_file_asks(tmp_path, slots) -> None:
    dataset = _dataset(
        tmp_path, slots, record(coil_maps=None), record(coil_maps=None, coil_maps_policy="estimate")
    )
    with pytest.raises(ValueError, match="does not ask for them to be estimated"):
        dataset[0]
    found = dataset[2]["sensitivity_complex"]
    inside = maps().abs().sum(0) > 0
    inside[:8], inside[-8:], inside[:, :8], inside[:, -8:] = False, False, False, False
    agree = (found.conj() * maps()).sum(0).abs()[inside]
    assert agree.min() > 0.99
    assert dataset[2]["sensitivity_complex"] is not None and len(dataset._estimates) == 1


def test_one_session_has_one_set_of_maps(tmp_path, slots) -> None:
    other = dataclasses.replace(scan(), coil_maps=maps().flip(0).expand(2, -1, -1, -1))
    given = record(contrasts={n: other if n == "t2w" else scan() for n in NAMES})
    with pytest.raises(ValueError, match="the contrasts have different coil maps"):
        _dataset(tmp_path, slots, given)[0]


def test_the_axis_of_the_lines_is_read_from_the_masks(tmp_path, slots) -> None:
    rows = record(contrasts={n: scan(axis=-2) for n in NAMES})
    assert _dataset(tmp_path, slots, record(), rows).line_axes() == {-1, -2}


def test_a_folder_without_a_session_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        find_session_files(tmp_path / "none")
    with pytest.raises(ValueError, match="holds no session file"):
        find_session_files(tmp_path)


def test_shared_maps_are_read_once_an_item_and_settings_once_a_file(tmp_path, slots) -> None:
    from collections import Counter
    from unittest.mock import patch

    from spectramr.data.plane.datasets import session_files as module

    read = Counter()
    original = module.SessionFile.plane

    def counted(self, key, index):
        read[key] += 1
        return original(self, key, index)

    dataset = _dataset(tmp_path, slots, record())
    with (
        patch.object(module.SessionFile, "plane", counted),
        patch.object(session_slots_module, "settled", side_effect=AssertionError("settled again")),
        patch.object(session_slots_module, "acquisition_row", side_effect=AssertionError("a row again")),
    ):
        dataset[0]
        assert read["coil_maps"] == 1 and read["contrasts/t1w/kspace"] == 1
        first = dataset[0]["acquisition_vector"]
        first.zero_()  # an item is the caller's to change
        assert dataset[0]["acquisition_vector"].any()


def test_each_file_says_for_itself_what_it_knows(tmp_path, slots) -> None:
    t1 = torch.full((SLICES, SIDE, SIDE), 900.0)
    paths = torch.rand(SLICES, len(NAMES), 6, 32)
    knows = record(object_maps={"t1_ms": t1}, scanner_errors={"motion_path": paths})
    dataset = _dataset(tmp_path, slots, knows, record(subject="p2"))
    assert dataset[0]["has_t1_ms"] and torch.equal(dataset[1]["motion_path"], paths[1])
    assert not dataset[2]["has_t1_ms"] and "t1_ms" not in dataset[2]
    with pytest.raises(ValueError, match="t1_ms"):
        dataset.refuse_unlike()


def test_settings_only_some_files_state_make_no_batch(tmp_path, slots) -> None:
    given = record(contrasts={n: scan(minutes=2.0) for n in NAMES})
    with pytest.raises(ValueError, match="minutes of t1w"):
        _dataset(tmp_path, slots, record(), given).refuse_unlike()


def test_the_stated_axis_is_that_of_every_scan(tmp_path, slots) -> None:
    full = {n: scan(phase_encode_axis=-1.0) for n in NAMES}
    assert _dataset(tmp_path, slots, record(contrasts=full)).phase_encode_axis == -1
    some = full | {"t1w": scan()}
    (tmp_path / "b").mkdir()
    assert _dataset(tmp_path / "b", slots, record(contrasts=some)).phase_encode_axis is None
