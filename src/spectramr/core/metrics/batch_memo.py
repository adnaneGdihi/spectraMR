"""Reuse a term several registered metrics take from the same inputs.

The metrics computer calls every column on its own, although many are slices of one
computation (the ``band_*`` columns index three band terms). A name holds the last value computed
under it, with weak references to its inputs, which are matched by identity and in-place version:
a new batch or an edited tensor recomputes, and a freed input drops the value, so a value must
never hold its own input. Nothing is reused while autograd records, where a shared graph would be
backpropagated twice, or for inference tensors, which carry no version counter.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch

__all__ = ["clear", "holding", "memo"]

type _Key = torch.Tensor | torch.Generator | None
type _Signature = tuple[tuple[Any, int] | None, ...]

_SLOTS: dict[str, list[tuple[_Signature, Any, tuple[int, ...]]]] = {}
#: Values kept per name.
_DEPTH: ContextVar[int] = ContextVar("spectramr_batch_memo_depth", default=1)


@contextmanager
def holding(depth: int) -> Generator[None]:
    """Keep the last ``depth`` values per name inside the block.

    Per-slice scoring (``sample_scores``) alternates between a batch and the views of its slices
    under every column, which one value per name cannot serve.
    """
    token = _DEPTH.set(depth)
    try:
        yield
    finally:
        _DEPTH.reset(token)


def _version(key: torch.Tensor | torch.Generator) -> int:
    """A tensor's in-place version; a generator is matched by identity alone."""
    return key._version if isinstance(key, torch.Tensor) else 0


def _signature(name: str, keys: tuple[_Key, ...]) -> _Signature | None:
    # Bound here because the module's globals are gone when inputs die at interpreter exit.
    def drop(dead: Any, slots: dict[str, Any] = _SLOTS) -> None:
        entries = slots.get(name, [])
        slots[name] = [e for e in entries if not any(i and i[0] is dead for i in e[0])]

    out: list[tuple[Any, int] | None] = []
    for key in keys:
        if key is None:
            out.append(None)
            continue
        if not isinstance(key, (torch.Tensor, torch.Generator)):
            raise TypeError(
                f"batch_memo keys on tensors, generators or None, got {type(key).__name__}."
            )
        if isinstance(key, torch.Tensor) and key.is_inference():
            return None
        out.append((weakref.ref(key, drop), _version(key)))
    return tuple(out)


def _value_versions(value: Any) -> tuple[int, ...]:
    """In-place versions of the tensors a held value is made of."""
    if isinstance(value, Mapping):
        value = tuple(value.values())
    parts = value if isinstance(value, (tuple, list)) else (value,)
    return tuple(p._version for p in parts if isinstance(p, torch.Tensor) and not p.is_inference())


def _matches(stored: _Signature, keys: tuple[_Key, ...]) -> bool:
    if len(stored) != len(keys):
        return False
    for entry, key in zip(stored, keys, strict=True):
        if entry is None or key is None:
            if entry is not None or key is not None:
                return False
            continue
        ref, version = entry
        if ref() is not key or _version(key) != version:
            return False
    return True


def memo[T](name: str, compute: Callable[[], T], *keys: _Key) -> T:
    """``compute()``, or a value still held under ``name`` from these same inputs."""
    if torch.is_grad_enabled() and any(
        isinstance(key, torch.Tensor) and key.requires_grad for key in keys
    ):
        return compute()
    entries = _SLOTS.get(name, [])
    for i, (stored, held, versions) in enumerate(entries):
        if _matches(stored, keys) and _value_versions(held) == versions:
            entries.append(entries.pop(i))  # most recently used last
            return held
    signature = _signature(name, keys)
    value = compute()
    if signature is not None:
        entries = [*_SLOTS.get(name, ()), (signature, value, _value_versions(value))]
        _SLOTS[name] = entries[-_DEPTH.get() :]
    return value


def clear() -> None:
    """Drop every held value (and the device memory it holds)."""
    _SLOTS.clear()
