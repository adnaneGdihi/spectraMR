"""The typed back-end seam of the NUFFT owner (``nufft_ops``): what a back end serves."""

from __future__ import annotations

from typing import Protocol

from torch import Tensor


class NufftBackend(Protocol):
    NAME: str
    DEVICE: str  # the torch device type it serves; any other tensor raises and is never moved

    def forward(self, image: Tensor, traj: Tensor, out: Tensor, threads: int | None = ...) -> None:
        """``image`` ``(..., H, W)`` into ``out`` ``(..., M)``; ``traj`` ``(2, M)``."""

    def adjoint(
        self,
        samples: Tensor,
        traj: Tensor,
        out: Tensor,
        weights: Tensor | None,
        threads: int | None = ...,
    ) -> None:
        """``samples`` ``(..., M)`` (times ``weights``) into ``out`` ``(..., H, W)``."""

    def dcf(self, traj: Tensor, im_size: tuple[int, int], iterations: int) -> Tensor:
        """Pipe-Menon density compensation, ``(M,)`` float32."""

    def prefix_dcf(
        self, traj: Tensor, lengths: Tensor, im_size: tuple[int, int], iterations: int, normalise: bool
    ) -> Tensor:
        """Pipe-Menon density of each prefix ``traj[:, :lengths[t]]``, ``(T, M)`` float32 (zero past it)."""
