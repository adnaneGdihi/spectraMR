"""One item of the ``solver_items`` route is what its files hold."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.index.solver_items_index import build_solver_items_index
from spectramr.data.index.solver_items_record import ITEM_KEY, SolverItem
from spectramr.data.plane.datasets.solver_items import SolverItemsDataset
from tests.unit.data import _solver_items as items


def _dataset(root, item, score) -> SolverItemsDataset:
    return SolverItemsDataset(build_solver_items_index(items.write(root, item)), score)


def test_an_item_holds_the_files_in_single_precision(tmp_path) -> None:
    given = items.dti()
    sample = _dataset(tmp_path, given, ["md"])[0]
    assert torch.equal(sample["input"], torch.from_numpy(given["data"]).float())
    for name, (value, _) in given["arrays"].items():
        assert torch.equal(sample[f"solver_array_{name}"], torch.from_numpy(value).float())
    md = torch.from_numpy(given["references"]["md"][0]).float()
    assert torch.equal(sample["solver_reference_md"], md) and torch.equal(sample["target"], md)
    assert sample["subject_id"] == "subject0" and "solver_item_valid" not in sample
    assert SolverItem.loads(sample[ITEM_KEY]).axes == tuple(given["axes"])


def test_complex_data_stay_complex(tmp_path) -> None:
    sample = _dataset(tmp_path, items.sense(), ["image"])[0]
    assert sample["input"].dtype == torch.complex64


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"holds": "complex"}, "numbers, and the record says 'complex'"),
        ({"data": -np.ones((7, 8, 6))}, "negative numbers"),
        ({"data": np.ones((7, 8, 6), complex), "holds": "complex"}, "are magnitudes: say so"),
    ],
)
def test_planted_data_that_are_not_what_the_record_says_raise(tmp_path, change, says) -> None:
    with pytest.raises(ValueError, match=says):
        _dataset(tmp_path, items.dti() | change, ["md"])[0]


def test_planted_a_data_file_of_another_rank_raises(tmp_path) -> None:
    dataset = _dataset(tmp_path, items.dti(), ["md"])
    np.save(dataset.records[0]["primary_path"], np.ones((8, 6)))
    with pytest.raises(ValueError, match="its record names"):
        dataset[0]


def test_planted_an_array_that_is_not_what_it_says_raises(tmp_path) -> None:
    given = items.dti()
    given["arrays"]["directions"] = (*given["arrays"]["directions"], "complex")
    with pytest.raises(ValueError, match="array directions"):
        _dataset(tmp_path, given, ["md"])[0]


def test_planted_a_score_the_item_does_not_hold_raises(tmp_path) -> None:
    with pytest.raises((KeyError, ValueError), match="fa"):
        _dataset(tmp_path, items.dti(), ["fa"])[0]
