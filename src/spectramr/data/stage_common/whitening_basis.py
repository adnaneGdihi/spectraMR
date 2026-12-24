"""One noise covariance's ZCA whitener, unwhitener and condition number, shared by the plane's
``CoilWhitening`` and its torchio twin."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.coil_basis import zca_whitener
from spectramr.infrastructure.physics.native_linalg import hermitian_eigh


class _Basis:
    """One ``Sigma``'s whitener, unwhitener and condition number, computed once.

    With a kept-coil mask ``keep`` the pair is ``Sigma_KK^{-1/2}`` and ``Sigma_KK^{1/2}``
    of the kept block, embedded at full size with zero rows and columns for dropped coils.
    """

    def __init__(self, cov: torch.Tensor, keep: torch.Tensor | None = None) -> None:
        self.coils = int(cov.shape[-1])
        index = None if keep is None or bool(keep.all()) else keep.nonzero().flatten()
        block = cov if index is None else cov[index][:, index]
        # The dtype it was fitted in: zca_whitener's Hermitian tolerance is that dtype's eps.
        whiten, unwhiten = zca_whitener(block)
        evals = hermitian_eigh(block.to(torch.complex128))[0]
        self.condition = float(evals[-1] / evals[0])
        self.kept = self.coils if index is None else int(index.numel())
        if index is None:
            self.whiten, self.unwhiten = whiten, unwhiten
        else:
            self.whiten = _embedded(whiten, index, self.coils)
            self.unwhiten = _embedded(unwhiten, index, self.coils)
        self.keep = None if index is None else keep.clone()

    def noise_covariance(self, dtype: torch.dtype) -> torch.Tensor:
        """The whitened ``noise_covariance``: identity on the kept coils, zero elsewhere."""
        eye = torch.eye(self.coils, dtype=dtype)
        return eye if self.keep is None else eye * self.keep.to(eye.real.dtype)


def _embedded(block: torch.Tensor, index: torch.Tensor, coils: int) -> torch.Tensor:
    full = torch.zeros(coils, coils, dtype=block.dtype)
    full[index[:, None], index[None, :]] = block
    return full
