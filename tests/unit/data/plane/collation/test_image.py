"""Parity of the plane image and slab collates with ``data/collation/strategies.py``."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.batch_types import TrainingBatch
from spectramr.data.collation import strategies as owner
from spectramr.data.plane import ScalarImage
from spectramr.data.plane.collation import image as plane
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.collation._same import assert_same, raised

torchio = twin(__name__, "torchio")


def _rand(*shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dtype.is_complex:
        return torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)).to(
            dtype
        )
    return torch.randn(shape, generator=g, dtype=torch.float64).to(dtype)


def _both(kwargs, batch, cls="ImageCollateStrategy"):
    want = getattr(owner, cls)(**kwargs).collate(batch)
    got = getattr(plane, cls)(**kwargs).collate(batch)
    assert_same(got, want)
    return got


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.float16])
def test_ragged_items_pad_to_the_batch_maximum(dtype):
    batch = [
        {"input": _rand(2, 5, 7, 3, dtype=dtype, seed=1), "id": "a", "n": 1},
        {"input": _rand(2, 8, 6, 2, dtype=dtype, seed=2), "id": "b", "n": 2},
        {"input": _rand(2, 8, 7, 3, dtype=dtype, seed=3), "id": "c", "n": 3},
    ]
    got = _both({"padding_value": 0.5}, batch)
    assert list(got) == ["input_padding", "input", "id", "n"]


def test_equal_items_squeeze_one_item_and_images():
    t = [_rand(1, 6, 4, 1, dtype=torch.complex64, seed=s) for s in range(3)]
    _both({"squeeze_depth_dim": True}, [{"kspace": t[0], "mask": t[1].real > 0}])
    _both({"squeeze_depth_dim": True}, [{"x": torchio.ScalarImage(tensor=v.real)} for v in t])
    _both({}, [{"x": ScalarImage(tensor=v.real), "s": 1.5} for v in t])
    ragged = [{"x": _rand(1, 4, 4, 1)}, {"x": _rand(1, 6, 4, 1)}]
    _both({"squeeze_depth_dim": True}, ragged)


def test_training_batch_items_merge_their_metadata():
    batch = [
        TrainingBatch(input=_rand(1, 4, 4), target=_rand(1, 4, 4, seed=s), metadata={"slice": s})
        for s in range(2)
    ]
    _both({}, batch)


def test_variable_shapes_and_flatten_records():
    batch = [{"x": _rand(1, 4, 4, 2)}, {"x": _rand(1, 4, 5, 2)}]
    _both({"allow_variable_shapes": True}, batch)
    batch = [
        {"x": _rand(1, 4, 4, 3, seed=s), "loc": torch.arange(4) + s, "k": torch.tensor(s)}
        for s in range(2)
    ]
    _both({"flatten_3d_to_2d": True}, batch)


@pytest.mark.parametrize("target_mode", ["middle", "flatten", "keep"])
@pytest.mark.parametrize(
    "depth, dtype", [(3, torch.float32), (5, torch.complex64), (1, torch.complex64)]
)
def test_slab_folds_depth_and_takes_the_centre_slice(target_mode, depth, dtype):
    batch = [
        {
            "input": _rand(2, 4, 5, depth, dtype=dtype, seed=s),
            "target": _rand(1, 4, 5 + s, depth, dtype=dtype, seed=9 + s),
        }
        for s in range(2)
    ]
    _both({"target_mode": target_mode}, batch, "SlabCollateStrategy")


def test_owner_errors_are_raised_with_the_owners_text():
    a, b = _rand(1, 4, 4), _rand(1, 6, 4)
    cases = [
        ({}, [{"x": a, "y": a}, {"x": a}]),
        ({}, [{"x": _rand(2, 4, 4)}, {"x": _rand(3, 4, 4)}]),
        ({"on_unequal_extent": "raise"}, [{"x": a}, {"x": b}]),
        ({"padding_mode": "reflect"}, [{"x": a}, {"x": b}]),
        ({"padding_mode": "replicate"}, [{"x": _rand(1, 2, 4, 4)}, {"x": _rand(1, 2, 6, 4)}]),
        ({}, []),
    ]
    for kwargs, batch in cases:
        want = raised(owner.ImageCollateStrategy(**kwargs).collate, batch)
        assert raised(plane.ImageCollateStrategy(**kwargs).collate, batch) == want


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "both"])
def test_non_finite_values_are_refused_as_the_owner_refuses_them(bad):
    x = _rand(2, 3, 4, dtype=torch.complex64)
    if bad == "both":
        x[0, 0, 0], x[1, 1, 1] = complex(float("nan"), 0), complex(0, float("inf"))
    else:
        x[0, 1, 2] = bad
    batch = [
        {"ok": _rand(2, 3, 4), "x": x},
        {"ok": _rand(2, 3, 4), "x": _rand(2, 3, 4, dtype=x.dtype)},
    ]
    want = raised(owner.ImageCollateStrategy().collate, batch)
    assert raised(plane.ImageCollateStrategy().collate, batch) == want
    _both({"validate_nans": False}, batch)
    nan_fill = [{"x": _rand(1, 4, 4)}, {"x": _rand(1, 6, 4)}]
    want = raised(owner.ImageCollateStrategy(padding_value=float("nan")).collate, nan_fill)
    assert raised(plane.ImageCollateStrategy(padding_value=float("nan")).collate, nan_fill) == want


def test_unknown_options_raise_at_construction():
    for kwargs in ({"padding_mode": "mirror"}, {"on_unequal_extent": "drop"}):
        with pytest.raises(ValueError):
            plane.ImageCollateStrategy(**kwargs)
    with pytest.raises(ValueError, match="Unknown slab target_mode"):
        plane.SlabCollateStrategy(target_mode="middl")


def test_out_buffers_are_filled_in_place_and_match_the_layout():
    batch = [{"input": _rand(1, 4, 6, seed=s), "target": _rand(1, 4, 5 + s)} for s in range(2)]
    strategy = plane.ImageCollateStrategy()
    layout = strategy.layout(batch)
    out = {k: torch.empty(shape, dtype=dtype) for k, (shape, dtype) in layout.items()}
    got = strategy.collate(batch, out=out)
    assert got["input"] is out["input"] and got["target"] is out["target"]
    assert_same(got, owner.ImageCollateStrategy().collate(batch))
    ring = torch.zeros(2, 1, 4, 6)
    aliased = [{"input": ring[1]}, {"input": ring[0]}]
    with pytest.raises(ValueError, match="overlaps"):
        strategy.collate(aliased, out={"input": ring})
    with pytest.raises(ValueError, match="does not write"):
        strategy.collate(batch, out={"other": torch.empty(1)})
