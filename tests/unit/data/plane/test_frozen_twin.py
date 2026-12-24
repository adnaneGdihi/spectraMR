"""The frozen-twin tape (``_frozen_twin``): a replay that diverges from the recording fails."""

from __future__ import annotations

import pytest
import torch

from tests.unit.data.plane import _frozen_twin as ft
from tests.unit.data.plane._twin_codec import FrozenCallable, thaw


def test_tensors_dtypes_and_nesting_thaw_bitwise():
    k = torch.randn(2, 3, dtype=torch.complex64)
    blobs = {"b0": k.reshape(-1).view(torch.uint8).numpy().copy()}
    frozen = {
        "__dict__": [
            ["k", {"__tensor__": 0, "dtype": "torch.complex64", "shape": [2, 3]}],
            ["t", {"__tuple__": [{"__dtype__": "torch.float16"}, {"__slice__": [1, 4, None]}]}],
            ["n", 3],
        ],
        "ordered": False,
    }
    out = thaw(frozen, blobs)
    assert torch.equal(out["k"], k) and out["t"] == (torch.float16, slice(1, 4)) and out["n"] == 3


def test_callables_thaw_by_name_and_an_unknown_tag_raises():
    assert isinstance(thaw([{"__callable__": "len"}], {})[0], FrozenCallable)
    with pytest.raises(ValueError, match="unknown frozen tag"):
        thaw({"__nope__": 1}, {})


def _replay(events: list) -> ft.TwinProxy:
    store = ft._Store.__new__(ft._Store)
    store.tapes, store.seen, store.blobs = {}, {}, []
    ft._ACTIVE.append((store, ft._Tape(events)))
    return ft.TwinProxy(store, "mod")


def test_a_replay_that_does_another_operation_fails():
    proxy = _replay([{"op": "mod.f", "proxy": True}])
    try:
        with pytest.raises(AssertionError, match=r"expected 'mod\.f'"):
            proxy.g  # noqa: B018
    finally:
        ft._ACTIVE.pop()


def test_a_recorded_exception_is_raised_again_and_an_unread_tape_fails_the_test():
    proxy = _replay([{"op": "mod.f", "raise": "builtins:ValueError", "bases": [], "msg": "bad"}])
    with pytest.raises(ValueError, match="bad"):
        proxy.f  # noqa: B018
    ft._ACTIVE[-1][1].events.append({"op": "mod.g", "value": 1})
    with pytest.raises(AssertionError, match="not exhausted"):
        ft.end()


def test_truth_and_signatures_are_read_from_the_tape():
    proxy = _replay(
        [{"op": "mod.__bool__", "value": False}, {"op": "run:<lambda>", "value": ["a"]}]
    )
    try:
        assert not proxy  # a proxy without __bool__ would fall back to __len__ and pop the wrong op
        assert ft.signature_params(lambda a: a) == ["a"]
    finally:
        ft._ACTIVE.pop()


def test_a_failed_tests_teardown_writes_are_not_checked_but_its_reads_still_are():
    proxy = _replay([{"op": "mod.f", "value": 1}, {"op": "mod.g", "value": 2}])
    ft.abandon()
    proxy.x = 0  # a monkeypatch undo after the test stopped mid-tape
    with pytest.raises(AssertionError, match="expected"):
        proxy.g  # noqa: B018
    ft.end()


def test_a_restoring_write_outside_any_test_is_neither_checked_nor_put_on_the_module_tape():
    store = ft._Store.__new__(ft._Store)
    store.tapes, store.seen, store.blobs = {}, {}, []
    saved = ft._ACTIVE[:]
    ft._ACTIVE.clear()
    try:
        ft.TwinProxy(store, "mod").x = 0  # a monkeypatch undo after the tape fixture closed
        assert not store.tapes or not any(t.events for t in store.tapes.values())
    finally:
        ft._ACTIVE[:] = saved


def test_planted_a_twin_called_without_the_tape_fixture_says_so():
    store = ft._Store.__new__(ft._Store)
    store.tapes, store.seen, store.blobs = {}, {}, []
    saved = ft._ACTIVE[:]
    ft._ACTIVE.clear()
    try:
        with pytest.raises(RuntimeError, match="_twin_tape fixture did not run"):
            ft.TwinProxy(store, "mod").f  # noqa: B018
    finally:
        ft._ACTIVE[:] = saved


def test_a_recorded_builtin_warning_keeps_its_category():
    warn = ["builtins", "UserWarning", ["UserWarning"], "seen"]
    proxy = _replay([{"op": "mod.f", "value": 1, "warn": [warn]}])
    with pytest.warns(UserWarning, match="seen") as caught:
        assert proxy.f == 1
    assert caught[0].category is UserWarning  # a same-named subclass breaks xdist's report
    ft.end()
