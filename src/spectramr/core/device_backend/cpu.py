"""The host CPU as a backend: always present, never an accelerator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch

from spectramr.core.device_backend.base import DeviceBackend, DeviceLike


class CpuBackend(DeviceBackend):
    device_type: ClassVar[str] = "cpu"
    is_accelerator: ClassVar[bool] = False
    reports_memory: ClassVar[bool] = False
    single_device: ClassVar[bool] = True

    def is_available(self) -> bool:
        return True

    def device_count(self) -> int:
        return 1

    def current_index(self) -> int:
        return 0

    def device(self, index: int | None = None) -> torch.device:
        self._check_index(index)
        return torch.device("cpu")

    def manual_seed_all(self, seed: int) -> None:
        torch.default_generator.manual_seed(seed)

    def get_rng_state_all(self) -> list[torch.Tensor]:
        return [torch.get_rng_state()]

    def set_rng_state_all(self, states: Sequence[torch.Tensor]) -> None:
        (state,) = states
        torch.set_rng_state(state)

    def set_rng_state(self, state: torch.Tensor, index: int | None = None) -> None:
        self._check_index(index)
        torch.set_rng_state(state)

    def synchronize(self, device: DeviceLike = None) -> None:
        """Nothing is queued asynchronously on the host."""

    def empty_cache(self) -> None:
        """The host has no device cache to release."""

    def oom_exceptions(self) -> tuple[type[BaseException], ...]:
        return ()
