"""``TensorMemo``: one value per key tensor object, version and extras; never a false hit."""

from __future__ import annotations

import gc

import pytest
import torch

from spectramr.core.tensor_memo import TensorMemo

pytestmark = pytest.mark.unit


def _counter():
    calls = []

    def compute(value):
        def run():
            calls.append(value)
            return value * 2

        return run

    return calls, compute


def test_the_same_key_hits() -> None:
    memo, (calls, compute), x = TensorMemo(), _counter(), torch.ones(3)
    first = memo.get_or_compute(x, compute(x))
    assert memo.get_or_compute(x, compute(x)) is first
    assert len(calls) == 1


def test_an_equal_valued_other_tensor_misses() -> None:
    memo, (calls, compute), x = TensorMemo(), _counter(), torch.ones(3)
    memo.get_or_compute(x, compute(x))
    y = x.clone()
    memo.get_or_compute(y, compute(y))
    assert len(calls) == 2


def test_an_in_place_write_to_the_key_misses() -> None:
    memo, (calls, compute), x = TensorMemo(), _counter(), torch.ones(3)
    memo.get_or_compute(x, compute(x))
    x.add_(1.0)
    assert torch.equal(memo.get_or_compute(x, compute(x)), torch.full((3,), 4.0))
    assert len(calls) == 2


def test_an_in_place_write_to_the_cached_value_misses() -> None:
    memo, (calls, compute), x = TensorMemo(), _counter(), torch.ones(3)
    memo.get_or_compute(x, compute(x)).zero_()
    assert torch.equal(memo.get_or_compute(x, compute(x)), torch.full((3,), 2.0))
    assert len(calls) == 2


def test_different_extras_miss() -> None:
    memo, (calls, compute), x = TensorMemo(), _counter(), torch.ones(3)
    a, b = object(), object()
    memo.get_or_compute(x, compute(x), a)
    memo.get_or_compute(x, compute(x), a)
    memo.get_or_compute(x, compute(x), b)
    assert len(calls) == 2


def test_the_entry_dies_with_its_key() -> None:
    memo = TensorMemo()
    x = torch.ones(3)
    memo.get_or_compute(x[:2], lambda: torch.zeros(3))
    del x
    gc.collect()
    assert len(memo) == 0


def test_inference_tensors_are_never_memoised() -> None:
    memo, (calls, compute) = TensorMemo(), _counter()
    with torch.inference_mode():
        x = torch.ones(3)
    memo.get_or_compute(x, compute(x))
    memo.get_or_compute(x, compute(x))
    assert len(calls) == 2 and len(memo) == 0


def test_an_inference_value_is_never_memoised() -> None:
    memo, x = TensorMemo(), torch.ones(3)

    def compute():
        with torch.inference_mode():
            return torch.zeros(3)

    memo.get_or_compute(x, compute)
    assert len(memo) == 0


def test_equal_slices_of_one_tensor_share_an_entry() -> None:
    """Two ``split`` passes over one tensor yield new view objects over the same data."""
    memo, base, calls = TensorMemo(slots=4), torch.arange(6.0).reshape(3, 2), []
    for _ in range(2):
        for piece in base.split(1):
            memo.get_or_compute(piece, lambda p=piece: calls.append(1) or p.sum())
    assert len(calls) == 3
    base[0].add_(1.0)  # a write through a view bumps the shared version
    memo.get_or_compute(base.split(1)[1], lambda: calls.append(1))
    assert len(calls) == 4


def test_differently_shaped_views_miss() -> None:
    memo, base, calls = TensorMemo(slots=4), torch.arange(6.0), []
    memo.get_or_compute(base[:3], lambda: calls.append(1))
    memo.get_or_compute(base[3:], lambda: calls.append(1))
    memo.get_or_compute(base[:3].reshape(3, 1), lambda: calls.append(1))
    assert len(calls) == 3


def test_the_oldest_entry_is_evicted() -> None:
    memo, keys, calls = TensorMemo(slots=2), [torch.ones(1) for _ in range(3)], []
    for k in keys:
        memo.get_or_compute(k, lambda: calls.append(1))
    memo.get_or_compute(keys[2], lambda: calls.append(1))
    memo.get_or_compute(keys[0], lambda: calls.append(1))
    assert len(calls) == 4 and len(memo) == 2
