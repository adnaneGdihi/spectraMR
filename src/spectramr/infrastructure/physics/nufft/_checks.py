"""Argument refusals of the NUFFT owner (``nufft_ops``); every message names the offending value."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

NORMS = ("none", "ortho")


def check_norm(norm: object) -> str:
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    return str(norm)


def check_im_size(im_size: Sequence[int]) -> tuple[int, int]:
    ok = (
        isinstance(im_size, Sequence)
        and len(im_size) == 2
        and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in im_size)
    )
    if not ok:
        raise ValueError(f"im_size must be two positive ints (H, W), got {im_size!r}")
    return int(im_size[0]), int(im_size[1])


def check_complex64(name: str, t: object, min_dim: int) -> Tensor:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.dtype != torch.complex64:
        raise TypeError(
            f"{name} must be complex64, got {t.dtype}; narrow it at the call site "
            "(the NUFFT is complex64 only)"
        )
    if t.dim() < min_dim:
        raise ValueError(f"{name} must have at least {min_dim} dims, got shape {tuple(t.shape)}")
    return t.resolve_conj().contiguous()


def check_traj(traj: object) -> Tensor:
    if not isinstance(traj, Tensor):
        raise TypeError(f"traj must be a torch.Tensor, got {type(traj).__name__}")
    if traj.dtype != torch.float32:
        raise TypeError(
            f"traj must be float32 radians per voxel, got {traj.dtype}; cast it at the call site"
        )
    if traj.dim() not in (2, 3):
        raise ValueError(f"traj must be (2, M) or (B, 2, M), got shape {tuple(traj.shape)}")
    axis = traj.dim() - 2
    if traj.shape[axis] != 2:
        hint = " (the (M, 2) layout is refused; transpose it at the call site)"
        raise ValueError(
            f"traj must be (2, M) or (B, 2, M) with row 0 on image axis 0, "
            f"got shape {tuple(traj.shape)}" + (hint if traj.shape[-1] == 2 else "")
        )
    return traj.contiguous()


def check_weights(weights: object, m: int) -> Tensor | None:
    if weights is None:
        return None
    if not isinstance(weights, Tensor) or weights.dtype != torch.float32:
        got = weights.dtype if isinstance(weights, Tensor) else type(weights).__name__
        raise TypeError(f"weights must be a float32 tensor, got {got}")
    if tuple(weights.shape) != (m,):
        raise ValueError(f"weights must have shape ({m},), got {tuple(weights.shape)}")
    return weights.contiguous()


def check_batch(traj: Tensor, data: Tensor, what: str, data_min_dim: int) -> None:
    if traj.dim() == 3 and (data.dim() < data_min_dim or data.shape[0] != traj.shape[0]):
        raise ValueError(
            f"a (B, 2, M) traj needs {what} whose leading axis is B={traj.shape[0]}, "
            f"got shape {tuple(data.shape)}"
        )
