"""Batched Hermitian ``eigh`` through ``spectramr_io``'s ``linalg:eigh`` op.

The op runs on the matrix's device (native Householder/QL in float64 on CPU, a batched Jacobi
kernel on torch's current stream on CUDA, with no host sync) and fixes each eigenvector's phase
so its largest-magnitude component is real and positive. That phase differs from LAPACK's and
cuSOLVER's, so a caller may only consume phase-invariant quantities: eigenvalues, magnitudes,
projectors ``v v^H``, ``V f(w) V^H``, or a phase it re-references itself.
"""

from __future__ import annotations

import torch

from spectramr.core import native_extension
from spectramr.core.device_backend.cuda import CudaBackend

_sio = native_extension.extension_for(
    "spectramr.infrastructure.physics.native_linalg needs the spectramr_io linalg:eigh op",
    ("eigh",),
)
_hermitian = native_extension.extension_submodule(
    "spectramr.infrastructure.physics.native_linalg", "hermitian", ("CUDA_MAX_N",)
)


def hermitian_eigh(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.linalg.eigh(matrix)`` (ascending, ``UPLO='L'``) up to each eigenvector's phase.

    ``matrix`` is ``(..., n, n)`` complex64 or complex128.
    """
    # The op is not differentiable, and above n = 32 its CUDA kernel takes complex64 only.
    if (torch.is_grad_enabled() and matrix.requires_grad) or (
        matrix.device.type == CudaBackend.device_type
        and matrix.shape[-1] > _hermitian.CUDA_MAX_N
        and matrix.dtype == torch.complex128
    ):
        return torch.linalg.eigh(matrix)
    return _sio.eigh(matrix.detach())


__all__ = ["hermitian_eigh"]
