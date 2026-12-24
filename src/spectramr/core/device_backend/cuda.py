"""The CUDA backend: the one place ``torch.cuda`` is named for seeding and RNG state."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch

from spectramr.core.device_backend.base import DeviceBackend, DeviceLike


class CudaBackend(DeviceBackend):
    device_type: ClassVar[str] = "cuda"
    rng_state_key: ClassVar[str | None] = "cuda"
    pins_host_memory: ClassVar[bool] = True

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available())

    def device_count(self) -> int:
        return int(torch.cuda.device_count())

    def current_index(self) -> int:
        return int(torch.cuda.current_device())

    def manual_seed_all(self, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    def get_rng_state_all(self) -> list[torch.Tensor]:
        return list(torch.cuda.get_rng_state_all())

    def set_rng_state_all(self, states: Sequence[torch.Tensor]) -> None:
        torch.cuda.set_rng_state_all(list(states))

    def set_rng_state(self, state: torch.Tensor, index: int | None = None) -> None:
        if index is None:
            torch.cuda.set_rng_state(state)
        else:
            torch.cuda.set_rng_state(state, device=index)

    def synchronize(self, device: DeviceLike = None) -> None:
        torch.cuda.synchronize(device)

    def record_event(self, device: DeviceLike = None) -> torch.cuda.Event:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        return event

    def new_stream(self, device: DeviceLike = None) -> torch.cuda.Stream:
        return torch.cuda.Stream(device)

    def is_capturing(self) -> bool:
        return bool(torch.cuda.is_current_stream_capturing())

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def memory_allocated(self, device: DeviceLike = None) -> int:
        return int(torch.cuda.memory_allocated(device))

    def max_memory_allocated(self, device: DeviceLike = None) -> int:
        return int(torch.cuda.max_memory_allocated(device))

    def memory_reserved(self, device: DeviceLike = None) -> int:
        return int(torch.cuda.memory_reserved(device))

    def reset_peak_memory_stats(self, device: DeviceLike = None) -> None:
        torch.cuda.reset_peak_memory_stats(device)

    def total_memory(self, device: DeviceLike = None) -> int:
        return int(torch.cuda.get_device_properties(device).total_memory)

    def mem_get_info(self, device: DeviceLike = None) -> tuple[int, int]:
        free, total = torch.cuda.mem_get_info(device)
        return int(free), int(total)

    def set_memory_fraction(self, fraction: float, device: DeviceLike = None) -> None:
        torch.cuda.set_per_process_memory_fraction(fraction, device)

    def set_device(self, index: int) -> None:
        torch.cuda.set_device(index)

    def init(self) -> None:
        torch.cuda.init()

    def stream_handle(self, device: DeviceLike = None) -> int:
        return int(torch.cuda.current_stream(device).cuda_stream)

    def device_name(self, device: DeviceLike = None) -> str:
        return torch.cuda.get_device_name(device)

    def device_capability(self, device: DeviceLike = None) -> tuple[int, int]:
        return torch.cuda.get_device_capability(device)

    def collective_backend(self) -> str:
        return "nccl"

    def oom_exceptions(self) -> tuple[type[BaseException], ...]:
        return (torch.cuda.OutOfMemoryError,)
