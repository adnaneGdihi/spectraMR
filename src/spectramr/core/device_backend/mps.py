"""The Apple MPS backend.

Constructible and policy-compatible. Only documented ``torch.mps`` calls are used. It has no
``rng_state_key`` (MPS generators are not part of a checkpoint) and reports no memory counters.
Operations this repository cannot verify without a Mac (autocast, complex FFT, bf16) raise
``NotImplementedError`` naming the operation, never falling back to CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch

from spectramr.core.device_backend.base import DeviceBackend, DeviceLike


class MpsBackend(DeviceBackend):
    device_type: ClassVar[str] = "mps"
    # torch.mps has no peak or total counters, so the memory features skip MPS, as they always did.
    reports_memory: ClassVar[bool] = False
    single_device: ClassVar[bool] = True

    def is_available(self) -> bool:
        try:
            return bool(torch.backends.mps.is_available())
        except AttributeError:  # a torch build without MPS
            return False

    def device_count(self) -> int:
        return 1 if self.is_available() else 0

    def current_index(self) -> int:
        return 0

    def manual_seed_all(self, seed: int) -> None:
        torch.mps.manual_seed(seed)

    def get_rng_state_all(self) -> list[torch.Tensor]:
        return [torch.mps.get_rng_state()]

    def set_rng_state_all(self, states: Sequence[torch.Tensor]) -> None:
        (state,) = states
        torch.mps.set_rng_state(state)

    def set_rng_state(self, state: torch.Tensor, index: int | None = None) -> None:
        self._check_index(index)
        torch.mps.set_rng_state(state)

    def synchronize(self, device: DeviceLike = None) -> None:
        torch.mps.synchronize()

    def empty_cache(self) -> None:
        torch.mps.empty_cache()

    def oom_exceptions(self) -> tuple[type[BaseException], ...]:
        """None: an MPS allocation failure is a plain ``RuntimeError``, which no class tells apart.

        Returning ``(RuntimeError,)`` would turn every ``except oom_exceptions(): raise`` guard
        into a clause that re-raises all runtime errors.
        """
        return ()

    def autocast_device_type(self) -> str:
        raise NotImplementedError(
            "MPS autocast and GradScaler is not implemented: it has not been verified on a Mac, "
            "and the MPS backend never falls back to CPU"
        )
