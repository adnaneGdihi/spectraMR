"""The Rust NUFFT back end: the only module that calls ``spectramr_io``'s NUFFT bindings.

Inputs are validated CPU tensors (``nufft_ops`` has done that); outputs are caller-allocated and
written in place. The kernel's summation order is fixed, so bytes do not depend on ``threads``.
"""

from __future__ import annotations

from functools import cache
from types import ModuleType

import torch
from torch import Tensor

from spectramr.core.native_extension import extension_for

NAME = "native"
DEVICE = "cpu"
_SYMBOLS = ("nufft2d_forward_into", "nufft2d_adjoint_into", "nufft2d_dcf", "nufft2d_prefix_dcf_into")


@cache  # a failed lookup raises and is not cached; a test clears it to see the absent wheel
def _ext() -> ModuleType:
    return extension_for("nufft2/nufft2_adjoint/nufft2_dcf on a CPU tensor", _SYMBOLS)


def forward(image: Tensor, traj: Tensor, out: Tensor, threads: int | None = None) -> None:
    """``image`` ``(..., H, W)`` into ``out`` ``(..., M)``; ``traj`` ``(2, M)``."""
    _ext().nufft2d_forward_into(traj.numpy(), image.numpy(), out.numpy(), threads=threads)


def adjoint(
    samples: Tensor,
    traj: Tensor,
    out: Tensor,
    weights: Tensor | None,
    threads: int | None = None,
) -> None:
    """``samples`` ``(..., M)`` (times ``weights``) into ``out`` ``(..., H, W)``."""
    wt = None if weights is None else weights.numpy()
    _ext().nufft2d_adjoint_into(
        traj.numpy(), samples.numpy(), out.numpy(), weights=wt, threads=threads
    )


def dcf(traj: Tensor, im_size: tuple[int, int], iterations: int) -> Tensor:
    """Pipe-Menon density compensation, ``(M,)`` float32."""
    got = _ext().nufft2d_dcf(traj.numpy(), im_size[0], im_size[1], iterations)
    return torch.from_numpy(got)


def prefix_dcf(
    traj: Tensor, lengths: Tensor, im_size: tuple[int, int], iterations: int, normalise: bool
) -> Tensor:
    """Pipe-Menon density of each prefix ``traj[:, :lengths[t]]``, ``(T, M)`` float32."""
    out = torch.empty((lengths.numel(), traj.shape[-1]), dtype=torch.float32)
    _ext().nufft2d_prefix_dcf_into(
        traj.numpy(), lengths.numpy(), im_size[0], im_size[1], iterations, out.numpy(), normalise
    )
    return out
