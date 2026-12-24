"""The one owner of coil-coloured noise: covariance ``Psi``, its Cholesky factor and its prewhitener.

``Psi`` (coils x coils, Hermitian positive definite) is the noise covariance. A draw is ``L w`` with
``L L^H = Psi``; the prewhitener is ``W = Psi^{-1/2}`` (ZCA, :func:`coil_basis.zca_whitener`), so
``W Psi W^H = I``. Two draws consume this factor and differ only in scale and stream: the
M4Raw sampler (level ``Psi`` as measured) and Robust SSDU injection (trace-``C`` shape, level from sigma).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from spectramr.infrastructure.physics.coil_basis import whiten_coils, zca_whitener

#: Registered ``ssdu.noise_covariance`` sources that carry a covariance; ``white`` carries none.
NOISE_COVARIANCE_SOURCES = ("white", "committed_m4raw")


def coil_noise_factor(cov: Tensor, *, trace_normalised: bool = False) -> Tensor:
    """Lower Cholesky factor of ``cov`` in complex128; with ``trace_normalised`` of ``cov * C / tr(cov)``.

    Raises:
        ValueError: on a non-square matrix or one that is not positive definite.
    Cost class: host-side once per run.
    """
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"covariance must be a square matrix, got shape {tuple(cov.shape)}.")
    sigma = cov.to(torch.complex128)
    if trace_normalised:
        sigma = sigma * (sigma.shape[0] / sigma.diagonal().real.sum())
    factor, info = torch.linalg.cholesky_ex(sigma)
    if int(info) != 0:
        raise ValueError(
            f"covariance is not positive definite (Cholesky failed at order {int(info)})."
        )
    return factor


@dataclass(frozen=True)
class CoilNoiseModel:
    """``Psi`` with the prewhitener ``W = Psi^{-1/2}`` and ``Psi^{1/2}``; built once, applied per batch."""

    covariance: Tensor
    whitener: Tensor
    unwhitener: Tensor

    @classmethod
    def from_covariance(cls, covariance: Tensor, *, max_condition: float = 1e6) -> "CoilNoiseModel":
        """Raises ValueError on a non-Hermitian, non-PSD or ill-conditioned ``covariance`` (no fallback)."""
        whitener, unwhitener = zca_whitener(covariance, max_condition=max_condition)
        return cls(covariance.to(torch.complex128), whitener, unwhitener)

    def whiten(self, kspace: Tensor) -> Tensor:
        """Apply ``W`` along the coil axis ``-3`` (device op, per batch)."""
        return whiten_coils(kspace, self.whitener.to(kspace.device))

    def whitened_covariance_deviation(self) -> float:
        """``||W Psi W^H - I||_F / sqrt(C)``: how far prewhitening is from exact (host, once per run)."""
        w = self.whitener.to(torch.complex128)
        eye = torch.eye(w.shape[0], dtype=torch.complex128)
        return float(torch.linalg.norm(w @ self.covariance @ w.conj().T - eye) / w.shape[0] ** 0.5)


def committed_noise_model() -> CoilNoiseModel:
    """The committed M4Raw single-repetition covariance as a :class:`CoilNoiseModel`."""
    from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

    return CoilNoiseModel.from_covariance(single_repetition_covariance(dtype=torch.complex128))


def noise_covariance_matrix(source: str) -> Tensor | None:
    """The covariance ``ssdu.noise_covariance`` names; ``None`` for ``white``.

    Raises:
        ValueError: on a source outside :data:`NOISE_COVARIANCE_SOURCES` (no silent default).
    """
    if source == "white":
        return None
    if source == "committed_m4raw":
        from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

        return single_repetition_covariance(dtype=torch.complex128)
    raise ValueError(
        f"unknown noise_covariance {source!r}; options: {list(NOISE_COVARIANCE_SOURCES)}."
    )


def injection_coil_factor(source: str) -> Tensor | None:
    """The trace-``C`` Cholesky factor for ``ssdu.noise_covariance``; ``None`` for ``white``."""
    cov = noise_covariance_matrix(source)
    if cov is None:
        return None
    return coil_noise_factor(cov, trace_normalised=True).to(torch.complex64)
