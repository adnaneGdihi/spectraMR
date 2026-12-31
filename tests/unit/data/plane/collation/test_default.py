"""Parity of the plane robust and flow collates (torch's walk, Rust stack) with the owners."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.batch_types import TrainingBatch
from spectramr.data.collation import strategies as owner
from spectramr.data.plane.collation import default as plane
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.collation._same import assert_same, raised

torchio = twin(__name__, "torchio")


def _item(k):
    return {
        "kspace": torch.randn(2, 3, 4, 5, dtype=torch.complex64),
        "image": torchio.ScalarImage(tensor=torch.rand(1, 4, 4, 1)),
        "id": f"s{k}",
        "scale": 0.5 + k,
        "slice": k,
        "flag": k % 2 == 0,
        "arr": np.full((2,), k, dtype=np.float32),
        "pair": (torch.tensor(k), "a"),
        "meta": {"te": torch.tensor([1.0 * k])},
    }


def test_robust_matches_the_owner():
    batch = [_item(0), None, _item(1)]
    assert_same(
        plane.RobustCollateStrategy().collate(batch), owner.RobustCollateStrategy().collate(batch)
    )
    assert plane.RobustCollateStrategy().collate([None]) is None
    images = [torchio.ScalarImage(tensor=torch.rand(1, 2, 2, 1)) for _ in range(2)]
    assert_same(
        plane.RobustCollateStrategy().collate(images), owner.RobustCollateStrategy().collate(images)
    )
    tb = [TrainingBatch(input=torch.rand(1, 2, 2), target=None, metadata={}) for _ in range(2)]
    assert (
        raised(plane.RobustCollateStrategy().collate, tb)[0]
        is raised(owner.RobustCollateStrategy().collate, tb)[0]
    )


def test_flow_matches_the_owner_and_refuses_ragged_keys():
    batch = [
        {"kspace": torch.randn(2, 1, 3, 4, 4, dtype=torch.complex64), "id": f"{k}"}
        for k in range(3)
    ]
    assert_same(
        plane.FlowCollateStrategy().collate(batch), owner.FlowCollateStrategy().collate(batch)
    )
    ragged = [batch[0], {"kspace": batch[1]["kspace"]}]
    assert raised(plane.FlowCollateStrategy().collate, ragged) == raised(
        owner.FlowCollateStrategy().collate, ragged
    )
    shapes = [{"x": torch.zeros(2)}, {"x": torch.zeros(3)}]
    assert raised(plane.FlowCollateStrategy().collate, shapes) == raised(
        owner.FlowCollateStrategy().collate, shapes
    )


def test_out_fills_top_level_keys():
    batch = [{"x": torch.rand(3, 4), "id": k} for k in range(2)]
    out = {"x": torch.empty(2, 3, 4)}
    got = plane.default_collate(batch, out=out)
    assert got["x"] is out["x"]
    assert_same(got, owner.FlowCollateStrategy().collate(batch))


def test_items_on_a_device_are_stacked_there_and_a_mixed_column_is_refused():
    # ``meta`` stands in for an accelerator: the Rust stack cannot read it either.
    row = [{"x": torch.zeros(2, 3, device="meta"), "y": torch.ones(2)} for _ in range(4)]
    out = plane.default_collate(row)
    assert out["x"].device.type == "meta" and out["x"].shape == (4, 2, 3)
    assert out["y"].device.type == "cpu"
    row[1]["x"] = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="differ in device"):
        plane.default_collate(row)
