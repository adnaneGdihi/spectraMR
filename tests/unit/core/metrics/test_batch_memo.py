"""batch_memo reuses a term only for the very tensors, unedited, it was computed from."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest
import torch

from spectramr.core.metrics import batch_memo


@pytest.fixture(autouse=True)
def _clear():
    batch_memo.clear()
    yield
    batch_memo.clear()


def _counting():
    calls = []

    def compute(x):
        calls.append(1)
        return x * 2

    return calls, compute


def test_same_tensors_reuse_the_value() -> None:
    calls, f = _counting()
    x = torch.ones(3)
    with torch.no_grad():
        a = batch_memo.memo("t", lambda: f(x), x, None)
        b = batch_memo.memo("t", lambda: f(x), x, None)
    assert a is b and len(calls) == 1


def test_new_tensor_or_in_place_edit_recomputes() -> None:
    calls, f = _counting()
    x, y = torch.ones(3), torch.ones(3)
    with torch.no_grad():
        batch_memo.memo("t", lambda: f(x), x)
        batch_memo.memo("t", lambda: f(y), y)
        y.add_(1)
        out = batch_memo.memo("t", lambda: f(y), y)
    assert len(calls) == 3 and torch.equal(out, torch.full((3,), 4.0))


def test_none_positions_must_match() -> None:
    calls, f = _counting()
    x = torch.ones(3)
    batch_memo.memo("t", lambda: f(x), x, None)
    batch_memo.memo("t", lambda: f(x), x, x)
    assert len(calls) == 2


def test_no_reuse_while_autograd_records() -> None:
    calls, f = _counting()
    x = torch.ones(3, requires_grad=True)
    batch_memo.memo("t", lambda: f(x), x)
    batch_memo.memo("t", lambda: f(x), x)
    assert len(calls) == 2


def test_inference_tensors_are_not_held() -> None:
    calls, f = _counting()
    with torch.inference_mode():
        x = torch.ones(3)
        batch_memo.memo("t", lambda: f(x), x)
        batch_memo.memo("t", lambda: f(x), x)
    assert len(calls) == 2


def test_non_tensor_key_raises() -> None:
    key: Any = "x"
    with pytest.raises(TypeError, match="tensors, generators or None"):
        batch_memo.memo("t", lambda: 1, key)


def test_a_generator_is_matched_by_identity_not_by_state() -> None:
    calls, f = _counting()
    x, g = torch.ones(3), torch.Generator().manual_seed(0)
    batch_memo.memo("t", lambda: f(x), x, g)
    torch.rand(2, generator=g)
    batch_memo.memo("t", lambda: f(x), x, g)
    assert len(calls) == 1
    batch_memo.memo("t", lambda: f(x), x, torch.Generator().manual_seed(0))
    assert len(calls) == 2


def test_holding_keeps_that_many_values_and_the_default_keeps_one() -> None:
    calls, f = _counting()
    whole = torch.ones(3, 2)
    views = [whole, whole[0:1], whole[1:2]]
    with batch_memo.holding(3):
        for x in views * 2:
            batch_memo.memo("t", lambda x=x: f(x), x)
        assert len(calls) == 3
    batch_memo.clear()
    for x in views * 2:
        batch_memo.memo("t", lambda x=x: f(x), x)
    assert len(calls) == 3 + 6


def test_a_value_is_dropped_with_its_input() -> None:
    inputs = [torch.ones(3)]
    batch_memo.memo("t", lambda: inputs[0].sum(), inputs[0])
    assert batch_memo._SLOTS["t"]
    inputs.clear()
    assert not batch_memo._SLOTS["t"]


def test_a_held_tensor_edited_in_place_is_not_handed_back() -> None:
    calls, f = _counting()
    x = torch.ones(3)
    batch_memo.memo("t", lambda: f(x), x).zero_()
    assert torch.equal(batch_memo.memo("t", lambda: f(x), x), torch.full((3,), 2.0))
    assert len(calls) == 2


def test_a_held_mapping_edited_in_place_is_not_handed_back() -> None:
    calls, f = _counting()
    x = torch.ones(3)
    batch_memo.memo("t", lambda: {"a": f(x)}, x)["a"].zero_()
    again = batch_memo.memo("t", lambda: {"a": f(x)}, x)
    assert torch.equal(again["a"], torch.full((3,), 2.0)) and len(calls) == 2


def test_inputs_that_outlive_the_module_die_quietly() -> None:
    """At interpreter exit the module's globals are gone before the last inputs are."""
    code = (
        "import torch\n"
        "from spectramr.core.metrics import batch_memo\n"
        "x = torch.ones(3)\n"
        "batch_memo.memo('t', lambda: x.sum(), x)\n"
        "batch_memo.__dict__['_SLOTS'] = None\n"
        "del x\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "Exception ignored" not in out.stderr


def test_the_most_recently_used_value_survives() -> None:
    calls, f = _counting()
    a, b, c = torch.ones(3), torch.ones(3), torch.ones(3)
    with batch_memo.holding(2):
        for x in (a, b, a, c, a):
            batch_memo.memo("t", lambda x=x: f(x), x)
    assert len(calls) == 3
