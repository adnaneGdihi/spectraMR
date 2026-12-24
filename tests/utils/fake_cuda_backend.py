"""A CUDA-shaped :class:`DeviceBackend` that runs on a CPU-only node and records its calls."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch

from spectramr.core.device_backend.base import DeviceBackend, DeviceLike
from spectramr.core.device_backend.registry import _BACKENDS


def replace_backend(backend: DeviceBackend) -> DeviceBackend:
    """Swap in ``backend`` for its device type and return the one it replaced (a test seam).

    A fake CUDA backend runs CUDA-shaped code on a CPU-only node. A non-backend raises, so the
    swap cannot hide a typo.
    """
    if not isinstance(backend, DeviceBackend):
        raise TypeError(f"expected a DeviceBackend, got {type(backend).__name__}")
    previous = _BACKENDS[backend.device_type]
    _BACKENDS[backend.device_type] = backend
    return previous


class FakeOutOfMemoryError(RuntimeError):
    """What the fake backend's allocator raises, so an OOM-retry path can be driven on CPU."""


class FakeCudaBackend(DeviceBackend):
    """Reports ``cuda`` with ``device_count`` devices; each owns a CPU generator state.

    Like the real thing, ``set_rng_state_all`` demands exactly one state per device.
    """

    device_type: ClassVar[str] = "cuda"
    rng_state_key: ClassVar[str | None] = "cuda"

    def __init__(self, device_count: int = 2, current: int = 0) -> None:
        self._count = device_count
        self._current = current
        self.calls: list[tuple[str, tuple]] = []
        self._states = [torch.Generator().manual_seed(i).get_state() for i in range(device_count)]

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return self._count

    def current_index(self) -> int:
        return self._current

    def manual_seed_all(self, seed: int) -> None:
        self.calls.append(("manual_seed_all", (seed,)))
        self._states = [
            torch.Generator().manual_seed(seed + i).get_state() for i in range(self._count)
        ]

    def get_rng_state_all(self) -> list[torch.Tensor]:
        return [s.clone() for s in self._states]

    def set_rng_state_all(self, states: Sequence[torch.Tensor]) -> None:
        self.calls.append(("set_rng_state_all", (len(states),)))
        if len(states) != self._count:
            raise RuntimeError(f"expected {self._count} states, got {len(states)}")
        self._states = [s.clone() for s in states]

    def set_rng_state(self, state: torch.Tensor, index: int | None = None) -> None:
        self.calls.append(("set_rng_state", (index,)))
        self._states[self._current if index is None else index] = state.clone()

    # -- memory: deterministic counters a test can set, never real device state ------------
    allocated: int = 1 << 20
    peak: int = 4 << 20
    reserved: int = 8 << 20
    total: int = 16 << 30

    def synchronize(self, device: DeviceLike = None) -> None:
        self.calls.append(("synchronize", (device,)))

    def empty_cache(self) -> None:
        self.calls.append(("empty_cache", ()))

    def memory_allocated(self, device: DeviceLike = None) -> int:
        return self.allocated

    def max_memory_allocated(self, device: DeviceLike = None) -> int:
        return self.peak

    def memory_reserved(self, device: DeviceLike = None) -> int:
        return self.reserved

    def reset_peak_memory_stats(self, device: DeviceLike = None) -> None:
        self.calls.append(("reset_peak_memory_stats", (device,)))
        self.peak = self.allocated

    def total_memory(self, device: DeviceLike = None) -> int:
        return self.total

    def mem_get_info(self, device: DeviceLike = None) -> tuple[int, int]:
        return self.total - self.reserved, self.total

    def set_memory_fraction(self, fraction: float, device: DeviceLike = None) -> None:
        self.calls.append(("set_memory_fraction", (fraction, device)))

    def set_device(self, index: int) -> None:
        self.current = index

    def collective_backend(self) -> str:
        return "nccl"

    def oom_exceptions(self) -> tuple[type[BaseException], ...]:
        return (FakeOutOfMemoryError,)
