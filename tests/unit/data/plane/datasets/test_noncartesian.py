"""One item of the ``noncartesian_samples`` route is what its files hold."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.index.noncartesian_index import build_noncartesian_index
from spectramr.data.plane.datasets.noncartesian import NonCartesianSamplesDataset
from tests.unit.data._noncartesian_slice import SIZE, slice_arrays, write_slices


def _dataset(root, count: int = 1) -> NonCartesianSamplesDataset:
    return NonCartesianSamplesDataset(build_noncartesian_index(write_slices(root, count)))


def test_an_item_holds_the_files_bitwise(tmp_path) -> None:
    dataset = _dataset(tmp_path, count=2)
    item, files = dataset[-1], slice_arrays(1)
    assert torch.equal(item["input"], files["samples"])
    assert torch.equal(item["trajectory"], files["trajectory_rad_per_voxel"])
    assert torch.equal(item["dcf"], files["density"])
    assert torch.equal(item["coil_maps"], files["coil_maps"])
    assert torch.equal(item["target"], files["reference"][None])
    assert item["target"].shape == (1, SIZE, SIZE) and item["subject_id"] == "subject1"
    assert len(dataset) == len(dataset.split_records()) == 2
    with pytest.raises(IndexError):
        dataset[2]


@pytest.mark.parametrize(
    ("name", "change", "says"),
    [
        ("s0_samples", lambda a: a[:, :-1], "samples per coil"),
        ("s0_samples", lambda a: a[:-1], "coil maps"),
        ("s0_samples", lambda a: a.real, "complex"),
        ("reference", lambda a: a[:-2], "a reference of"),
    ],
)
def test_planted_files_that_do_not_belong_together_raise(tmp_path, name, change, says) -> None:
    dataset = _dataset(tmp_path)
    path = tmp_path / "s0" / f"{name}.npy"
    np.save(path, change(np.load(path)))
    with pytest.raises(ValueError, match=says):
        dataset[0]
