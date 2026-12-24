"""Retarget a monkeypatch to every module that looks a name up, and prove it was reached.

When a module is split, a name that one namespace looked up is looked up from several. A patch
on only one of them passes silently if the scenario never exercises it, so every site is
patched with ``raising=True`` and the fake is a counter the test asserts was called.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

import pytest


class CallCounter:
    """A fake that records its calls and delegates to ``result`` (a value or a callable)."""

    def __init__(self, result: Any = None) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self._result = result

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self._result(*args, **kwargs) if callable(self._result) else self._result

    @property
    def called(self) -> bool:
        return bool(self.calls)

    def assert_called(self, times: int | None = None) -> None:
        assert self.calls, "the patched name was never looked up: a stale patch target"
        if times is not None:
            assert len(self.calls) == times, f"called {len(self.calls)} times, expected {times}"


def patch_name(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    fake: Callable[..., Any] | Any,
    *modules: ModuleType,
) -> None:
    """Patch ``name`` on each of ``modules``; a module without it raises (``raising=True``)."""
    if not modules:
        raise ValueError("patch_name needs at least one module to patch")
    for module in modules:
        monkeypatch.setattr(module, name, fake, raising=True)


def patch_called(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    fake: Callable[..., Any] | Any,
    *modules: ModuleType,
) -> CallCounter:
    """:func:`patch_name` with a counter that must have been called when the test finishes."""
    counter = CallCounter(fake)
    patch_name(monkeypatch, name, counter, *modules)
    request.addfinalizer(counter.assert_called)
    return counter
