"""Parity of the plane physics collate with ``PhysicsCollateStrategy``."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.collation.strategies import PhysicsCollateStrategy as Owner
from spectramr.data.plane.collation.physics import PhysicsCollateStrategy
from tests.unit.data.plane.collation._same import assert_same, raised


def _r(*shape, dtype=torch.float32):
    return torch.randn(*shape, dtype=torch.float64).to(dtype)


@pytest.mark.parametrize(
    "shapes",
    [[(5,), (3,)], [(4, 2), (6, 2)], [(2, 4), (2, 6)], [(2, 3, 4), (2, 3, 7)], [(3, 3), (3, 3)]],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_dict_tuple_and_tensor_batches(shapes, dtype):
    dicts = [
        {"traj": _r(*s, dtype=dtype), "dcf": _r(2), "name": f"n{k}"} for k, s in enumerate(shapes)
    ]
    assert_same(PhysicsCollateStrategy().collate([*dicts, None]), Owner().collate([*dicts, None]))
    tuples = [(_r(*s, dtype=dtype), "x") for s in shapes]
    assert_same(PhysicsCollateStrategy().collate(tuples), Owner().collate(tuples))
    tensors = [_r(*s, dtype=dtype) for s in shapes]
    assert_same(PhysicsCollateStrategy().collate(tensors), Owner().collate(tensors))


def test_nested_tuples_ragged_keys_and_refusals():
    batch = [{"acc": (_r(3), _r(2, 2)), "k": _r(4)}, {"acc": (_r(5), _r(2, 2))}]
    assert_same(PhysicsCollateStrategy().collate(batch), Owner().collate(batch))
    assert PhysicsCollateStrategy().collate([]) is None
    assert PhysicsCollateStrategy().collate([None]) is None
    assert_same(PhysicsCollateStrategy().collate([1.0, 2.0]), Owner().collate([1.0, 2.0]))
    bad = [{"t": _r(2, 3, 4)}, {"t": _r(2, 4, 5)}]
    assert raised(PhysicsCollateStrategy().collate, bad) == raised(Owner().collate, bad)


def test_out_slots():
    batch = [{"t": _r(3)}, {"t": _r(5)}]
    out = {"t": torch.empty(2, 5), "t_mask": torch.empty(2, 5, dtype=torch.bool)}
    got = PhysicsCollateStrategy().collate(batch, out=out)
    assert got["t"] is out["t"] and got["t_mask"] is out["t_mask"]
    assert_same(got, Owner().collate(batch))
