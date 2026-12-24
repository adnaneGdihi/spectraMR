"""A small memo keyed on a tensor's identity, view geometry and in-place version.

For values that are a pure function of a tensor the caller hands over repeatedly within
one batch (coil maps from the measured input, the spectrum of those maps). A content
hash would cost a host sync per call; identity plus the autograd version counter costs
nothing and cannot hit falsely:

- a view is keyed on its base tensor and its geometry (offset, shape, stride, dtype), so
  two slices of one tensor taken the same way share an entry, as they share their data;
- the base is held weakly, so a freed tensor whose address is reused never matches, and
  its entries are dropped as soon as it is collected;
- an in-place write to the key (through any view: views share the version counter), or
  to a cached tensor value, forces a recompute;
- ``extras`` are compared by identity and must be long-lived (a process, a config).

Inference-mode tensors carry no version counter, so they are never memoised.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["TensorMemo"]


def _version(value: Any) -> int | None:
    return value._version if isinstance(value, torch.Tensor) else None


@dataclass
class _Entry[V]:
    root: weakref.ref[torch.Tensor]
    version: int
    extras: tuple[Any, ...]
    value: V
    value_version: int | None
    finalizer: weakref.finalize
    token: object


class TensorMemo[V]:
    """Holds the values last computed for up to ``slots`` keys, oldest evicted first."""

    def __init__(self, slots: int = 1) -> None:
        if slots < 1:
            raise ValueError(f"slots must be >= 1, got {slots}.")
        self._slots = slots
        self._entries: OrderedDict[tuple[Any, ...], _Entry[V]] = OrderedDict()

    def get_or_compute(self, key: torch.Tensor, compute: Callable[[], V], *extras: Any) -> V:
        """``compute()`` once per (key data, key version, extras); the cached value after."""
        if key.is_inference():
            return compute()
        root = key._base if key._base is not None else key
        index = (
            id(root),
            key.storage_offset(),
            tuple(key.shape),
            key.stride(),
            key.dtype,
            tuple(id(e) for e in extras),
        )
        entry = self._entries.get(index)
        if (
            entry is not None
            and entry.root() is root
            and entry.version == key._version
            and all(a is b for a, b in zip(entry.extras, extras, strict=True))
            and entry.value_version == _version(entry.value)
        ):
            if index in self._entries:  # a collection may have expired it meanwhile
                self._entries.move_to_end(index)
            return entry.value
        value = compute()
        if not (isinstance(value, torch.Tensor) and value.is_inference()):
            self._store(index, root, key._version, extras, value)
        return value

    def clear(self) -> None:
        """Drop every entry."""
        for entry in list(self._entries.values()):
            entry.finalizer.detach()
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def _store(
        self,
        index: tuple[Any, ...],
        root: torch.Tensor,
        version: int,
        extras: tuple[Any, ...],
        value: V,
    ) -> None:
        old = self._entries.pop(index, None)
        if old is not None:
            old.finalizer.detach()
        while len(self._entries) >= self._slots:
            _, evicted = self._entries.popitem(last=False)
            evicted.finalizer.detach()
        token = object()
        finalizer = weakref.finalize(root, self._expire, index, token)
        finalizer.atexit = False
        self._entries[index] = _Entry(
            root=weakref.ref(root),
            version=version,
            extras=extras,
            value=value,
            value_version=_version(value),
            finalizer=finalizer,
            token=token,
        )

    def _expire(self, index: tuple[Any, ...], token: object) -> None:
        entry = self._entries.get(index)
        if entry is not None and entry.token is token:
            del self._entries[index]
