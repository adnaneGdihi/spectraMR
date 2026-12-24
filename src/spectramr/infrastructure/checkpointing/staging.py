"""Pinned host staging for the asynchronous checkpoint write (``checkpoint.async_write``).

``submit`` enqueues one ``copy_(non_blocking=True)`` per CUDA tensor into a pinned buffer
and records an event per device; the writer thread waits on the events, so the training
step pays only the enqueue. Safety rests on stream order: the copy is queued on the
tensor's device's current stream at ``submit``, so a later in-place update queued on that
same stream cannot overtake it. A tensor last written on another stream, with no event
linking it to the current one, is outside that guarantee and cannot be detected here.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import torch

from spectramr.core.device_backend import DeviceBackend, accelerator_backends, backend_for

MAX_SNAPSHOTS = 2  # the one being written and the one being staged


class StagingError(RuntimeError):
    """Pinned staging could not be set up; the message names the knob that selects it."""


def _device_event(device: torch.device) -> Any:
    return backend_for(device).record_event(device)


def _pinned_like(src: torch.Tensor) -> torch.Tensor:
    try:
        return torch.empty_like(src, device="cpu", pin_memory=True)
    except RuntimeError as exc:
        raise StagingError(
            f"cannot allocate pinned host memory for a {tuple(src.shape)} {src.dtype} "
            f"checkpoint snapshot ({exc}); set checkpoint.async_write: false to write "
            "checkpoints synchronously"
        ) from exc


class StagingSlot:
    """The pinned buffers of one snapshot; reused by the next snapshot of the same shapes."""

    def __init__(self, pool: StagingPool) -> None:
        self._pool = pool
        self._buffers: dict[tuple, list[torch.Tensor]] = {}
        self._cursor: dict[tuple, int] = {}
        self._events: dict[torch.device, Any] = {}

    def begin(self) -> None:
        self._cursor = {}
        self._events = {}

    def stage(self, src: torch.Tensor) -> torch.Tensor:
        if any(backend.is_capturing() for backend in accelerator_backends()):
            raise StagingError("cannot snapshot a tensor while a CUDA graph is capturing")
        key = (src.dtype, tuple(src.shape), tuple(src.stride()))
        bucket = self._buffers.setdefault(key, [])
        i = self._cursor.get(key, 0)
        if i == len(bucket):
            bucket.append(self._pool.alloc(src))
        self._cursor[key] = i + 1
        dst = bucket[i]
        dst.copy_(src.detach(), non_blocking=True)
        self._events[src.device] = None  # one event per device, recorded once in ``seal``
        return dst

    def seal(self) -> None:
        """Record the event after every copy is queued; drop buffers this snapshot did not use."""
        for device in self._events:
            self._events[device] = self._pool.event(device)
        self._buffers = {
            k: v[: self._cursor[k]] for k, v in self._buffers.items() if k in self._cursor
        }

    def wait(self) -> None:
        for event in self._events.values():
            event.synchronize()

    def abort(self) -> None:
        """Staging failed part-way: let queued copies finish before the buffers are reused."""
        for device in self._events:
            if device.type != "cpu":
                backend_for(device).synchronize(device)
        self.release()

    def release(self) -> None:
        self._events = {}
        self._pool.release(self)


class StagingPool:
    """At most ``MAX_SNAPSHOTS`` slots, so pinned memory is bounded by two state copies."""

    def __init__(
        self,
        device_types: tuple[str, ...] | None = None,
        alloc: Callable[[torch.Tensor], torch.Tensor] = _pinned_like,
        event: Callable[[torch.device], Any] = _device_event,
    ) -> None:
        self.device_types = (
            tuple(
                backend.device_type
                for backend in accelerator_backends()
                if type(backend).record_event is not DeviceBackend.record_event
            )
            if device_types is None
            else device_types
        )
        self.alloc = alloc
        self.event = event
        self._lock = threading.Lock()
        self._free = [StagingSlot(self) for _ in range(MAX_SNAPSHOTS)]
        self.high_water = 0

    def acquire(self) -> StagingSlot:
        with self._lock:
            if not self._free:
                raise StagingError(f"more than {MAX_SNAPSHOTS} checkpoint snapshots in flight")
            slot = self._free.pop(0)
            self.high_water = max(self.high_water, MAX_SNAPSHOTS - len(self._free))
        slot.begin()
        return slot

    def release(self, slot: StagingSlot) -> None:
        with self._lock:
            if slot not in self._free:
                self._free.insert(0, slot)  # LIFO: the warm slot is reused

    def stages(self, tensor: torch.Tensor) -> bool:
        """Strided tensors on a staged device type; sparse or exotic layouts copy inline."""
        return (
            tensor.device.type in self.device_types
            and tensor.layout is torch.strided
            and tensor.numel() > 0
        )
