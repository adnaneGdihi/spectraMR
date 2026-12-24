"""Per-slice SVD coil compression.

Reduces multi-coil k-space ``(S, C, H, W)`` (complex) or ``(S, 2*C, H, W)`` (real
interleaved) to ``K <= C`` virtual coils per slice. The fit and projection run in
spectramr_io (:mod:`~spectramr.infrastructure.physics.coil_native`).

References:

- Buehrer, M. et al. (2007). "Array compression for MRI with large coil
  arrays." MRM 57(6):1131-1139.
"""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics import coil_native

#: The basis conventions the two routes already used on dev. Each is kept as it was, so
#: neither route changes numerically: ``"svd"`` is the input-fit transform's SVD basis,
#: ``"eigh"`` is the loader's covariance-eigendecomposition basis (ascending eigenvalue order).
BASIS_SOLVERS: tuple[str, ...] = ("svd", "eigh")


def _require_host(x: torch.Tensor) -> None:
    if not coil_native.on_host(x):
        raise NotImplementedError(
            f"per-slice SVD bases run in spectramr_io on CPU tensors without autograd; got "
            f"{x.device.type} {x.dtype} (requires_grad={x.requires_grad})"
        )


def fit_svd_bases(
    kspace: torch.Tensor,
    num_virtual_coils: int,
    calibration_lines: int | None = None,
    solver: str = "svd",
) -> torch.Tensor:
    """Fit one coil basis per slice: ``(S, C|2C, H, W)`` -> ``(S, C, K)``.

    One batched call over the slice axis. With ``solver="svd"`` each slice's basis is the leading
    ``K`` left-singular vectors of its ``(C, H*W)`` matrix. With
    ``solver="eigh"`` it is the trailing ``K`` eigenvectors of the coil covariance divided by the
    sample count, in ascending order, as the loader computed it on dev.
    """
    if kspace.dim() != 4:
        raise ValueError(f"Expected 4D (S,C,H,W) kspace, got {kspace.dim()}D")
    if solver not in BASIS_SOLVERS:
        raise ValueError(f"unknown basis solver {solver!r}; expected one of {BASIS_SOLVERS}")
    _require_host(kspace)
    ch = kspace.shape[1]
    if num_virtual_coils > (ch if kspace.is_complex() else ch // 2):
        raise ValueError(f"num_virtual_coils={num_virtual_coils} exceeds n_coils={ch}")
    return coil_native.fit_bases(kspace, num_virtual_coils, calibration_lines, solver)


def apply_svd_bases(kspace: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
    """Project ``(S, C|2C, H, W)`` through per-slice bases ``(S, C, K)`` -> ``(S, K, H, W)``.

    Output keeps the input layout: complex stays complex, real-interleaved stays
    real-interleaved (``2K`` channels).
    """
    _require_host(kspace)
    ch = kspace.shape[1]
    c = ch if kspace.is_complex() else ch // 2
    if tuple(bases.shape[:2]) != (kspace.shape[0], c):
        raise ValueError(
            f"bases shape {tuple(bases.shape)} incompatible with (S={kspace.shape[0]}, C={c})"
        )
    return coil_native.apply_bases(kspace, bases)


__all__ = [
    "BASIS_SOLVERS",
    "apply_svd_bases",
    "fit_svd_bases",
]
