"""``DeviceBackend``: how the framework talks to one kind of device.

Which device a run uses is decided once, in :mod:`spectramr.core.compute_device`. This layer
answers the other question — seeding, RNG state, device counts — so no caller names a vendor
(``torch.cuda``, ``torch.mps``). Shaped after DeepSpeed's accelerator abstraction: one ABC, one
class per backend, no ``if name == "cuda"`` outside the backend that means it.

It deliberately does not use the word "accelerator", which here means MRI k-space undersampling.
A method is added when its first production caller is, never ahead of it (non-negotiable 16).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

import torch

#: What a backend accepts to name one of its devices; ``None`` is the current device.
type DeviceLike = torch.device | int | None


class DeviceBackend(ABC):
    """How the framework talks to one device type: seeding, RNG state, memory, sync, autocast."""

    #: The ``torch.device.type`` this backend serves: ``"cuda"``, ``"cpu"`` or ``"mps"``.
    device_type: ClassVar[str]
    #: Whether it is an accelerator rather than the host CPU.
    is_accelerator: ClassVar[bool] = True
    #: Key a checkpoint stores this backend's generators under; ``None`` = not checkpointed.
    rng_state_key: ClassVar[str | None] = None
    #: Whether it has device memory counters. A backend without them raises on the ``memory_*``
    #: methods instead of reporting a number that means nothing; callers gate on this flag.
    reports_memory: ClassVar[bool] = True
    #: Whether page-locked host buffers speed its host-to-device copies (``DataLoader(pin_memory=True)``).
    pins_host_memory: ClassVar[bool] = False
    #: A backend with exactly one device (index 0), such as the host CPU or MPS.
    single_device: ClassVar[bool] = False

    @abstractmethod
    def is_available(self) -> bool:
        """Whether this process can use the device type at all."""

    @abstractmethod
    def device_count(self) -> int:
        """Devices of this type visible to the process."""

    @abstractmethod
    def current_index(self) -> int:
        """Index of the device this process currently draws from."""

    @abstractmethod
    def manual_seed_all(self, seed: int) -> None:
        """Seed every device of this type."""

    @abstractmethod
    def get_rng_state_all(self) -> list[torch.Tensor]:
        """One RNG state per visible device."""

    @abstractmethod
    def set_rng_state_all(self, states: Sequence[torch.Tensor]) -> None:
        """Restore exactly one state per visible device."""

    @abstractmethod
    def set_rng_state(self, state: torch.Tensor, index: int | None = None) -> None:
        """Restore one device's state; ``None`` is the current device."""

    @abstractmethod
    def synchronize(self, device: DeviceLike = None) -> None:
        """Block until the device's queued work has finished."""

    def record_event(self, device: DeviceLike = None) -> Any:
        """An event recorded on the device's current stream; ``.synchronize()`` waits for it."""
        raise self._unsupported("record_event")

    def new_stream(self, device: DeviceLike = None) -> Any:
        """A new side stream on the device, for copies that overlap the current stream's work."""
        raise self._unsupported("new_stream")

    def is_capturing(self) -> bool:
        """Whether the current stream is being captured into a graph (False where none exists)."""
        return False

    @abstractmethod
    def empty_cache(self) -> None:
        """Return cached allocator blocks to the driver."""

    def _unsupported(self, what: str) -> NotImplementedError:
        return NotImplementedError(
            f"{type(self).__name__} has no {what}: gate on backend.reports_memory instead of "
            "reading a number that means nothing"
        )

    def memory_allocated(self, device: DeviceLike = None) -> int:
        """Bytes held by live tensors."""
        raise self._unsupported("memory_allocated")

    def max_memory_allocated(self, device: DeviceLike = None) -> int:
        """Peak bytes held by live tensors since the last :meth:`reset_peak_memory_stats`."""
        raise self._unsupported("max_memory_allocated")

    def memory_reserved(self, device: DeviceLike = None) -> int:
        """Bytes the allocator holds from the driver, in use or cached."""
        raise self._unsupported("memory_reserved")

    def reset_peak_memory_stats(self, device: DeviceLike = None) -> None:
        """Restart the peak counters."""
        raise self._unsupported("reset_peak_memory_stats")

    def total_memory(self, device: DeviceLike = None) -> int:
        """Total device memory in bytes."""
        raise self._unsupported("total_memory")

    def mem_get_info(self, device: DeviceLike = None) -> tuple[int, int]:
        """``(free, total)`` device memory in bytes."""
        raise self._unsupported("mem_get_info")

    def set_memory_fraction(self, fraction: float, device: DeviceLike = None) -> None:
        """Cap this process's share of the device's memory."""
        raise self._unsupported("set_memory_fraction")

    @abstractmethod
    def oom_exceptions(self) -> tuple[type[BaseException], ...]:
        """What an allocation failure on this device raises; ``()`` when nothing is caught."""

    def _check_index(self, index: int | None) -> None:
        if self.single_device and index not in (None, 0):
            raise IndexError(f"{type(self).__name__} has one device (index 0), got index {index}")

    def device(self, index: int | None = None) -> torch.device:
        """The ``torch.device`` for device ``index`` of this type; ``None`` is the current one."""
        self._check_index(index)
        return torch.device(self.device_type, self.current_index() if index is None else index)

    def collective_backend(self) -> str:
        """The native ``torch.distributed`` backend for this device type; ``gloo`` unless it has its own."""
        return "gloo"

    def set_device(self, index: int) -> None:
        """Make device ``index`` of this type the current one for this process."""
        self._check_index(index)

    def init(self) -> None:
        """Initialise the device runtime in this process."""
        raise NotImplementedError(f"{type(self).__name__} has no runtime to initialise")

    def stream_handle(self, device: DeviceLike = None) -> int:
        """The native handle of ``device``'s current stream, for a kernel launched outside torch."""
        raise NotImplementedError(f"{type(self).__name__} has no stream handle")

    def device_name(self, device: DeviceLike = None) -> str:
        """The marketing name of ``device``."""
        raise NotImplementedError(f"{type(self).__name__} has no device name")

    def device_capability(self, device: DeviceLike = None) -> tuple[int, int]:
        """The compute capability ``(major, minor)`` of ``device``."""
        raise NotImplementedError(f"{type(self).__name__} has no compute capability")

    def autocast_device_type(self) -> str:
        """The ``device_type`` ``torch.amp.autocast`` and ``GradScaler`` take for this backend."""
        return self.device_type

    def __repr__(self) -> str:
        return f"{type(self).__name__}(device_type={self.device_type!r})"
