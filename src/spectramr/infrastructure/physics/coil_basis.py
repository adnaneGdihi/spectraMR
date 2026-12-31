"""Coil basis: ZCA whitening, the measurement-noise owner, and the coil-map phase anchor.

Whitening uses the Hermitian ``Sigma^{-1/2}`` (ZCA), not the inverse Cholesky factor:
``(P Sigma P^T)^{-1/2} P = P Sigma^{-1/2}`` for a coil permutation ``P``, so a
per-channel operation after whitening commutes with the coil order. ``chol(P Sigma P^T)``
is not ``P chol(Sigma) P^T``, so a Cholesky whitener does not.

:func:`measurement_noise_sigma` is the one owner of the per-sample complex noise std
``sigma_s`` a noise-level DC layer reads, for training (the diffusion strategy) and
predict (the cold-diffusion inference strategy) alike.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from spectramr.infrastructure.physics import coil_native
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.infrastructure.physics.m4raw_noise import committed_noise_sigma, committed_raw_sigma
from spectramr.infrastructure.physics.native_linalg import hermitian_eigh


def zca_whitener(cov: Tensor, *, max_condition: float = 1e6) -> tuple[Tensor, Tensor]:
    """``(Sigma^{-1/2}, Sigma^{1/2})`` of a Hermitian positive-definite ``[C, C]`` covariance.

    Computed once in complex128 from ``eigh`` and returned as complex64. Not for a
    per-step path: the condition check reads the eigenvalues on the host.

    Raises:
        ValueError: on a non-square or non-Hermitian matrix, a non-positive eigenvalue,
            or a condition number above ``max_condition``.
    """
    if cov.dim() != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"cov must be a square [C, C] matrix, got shape {tuple(cov.shape)}.")
    sigma = cov.to(torch.complex128)
    # Gross asymmetry only: a fitted matrix is Hermitian to its input precision, then symmetrised.
    tol = 100.0 * torch.finfo(cov.real.dtype if cov.is_complex() else cov.dtype).eps
    if float((sigma - sigma.conj().T).abs().max()) > tol * float(sigma.abs().max()):
        raise ValueError(
            "cov is not Hermitian; a noise covariance must equal its conjugate transpose."
        )
    evals, evecs = hermitian_eigh(0.5 * (sigma + sigma.conj().T))
    low, high = float(evals[0]), float(evals[-1])
    if low <= 0.0:
        raise ValueError(f"cov is not positive definite: smallest eigenvalue {low:.3e}.")
    condition = high / low
    if condition > max_condition:
        raise ValueError(
            f"cov has condition number {condition:.3e} > max_condition={max_condition:.1e}; "
            "whitening would amplify the weakest eigen-channel's noise without bound."
        )
    root = evals.sqrt().to(evecs.dtype)
    whiten = (evecs / root) @ evecs.conj().T
    unwhiten = (evecs * root) @ evecs.conj().T
    return whiten.to(torch.complex64), unwhiten.to(torch.complex64)


def whiten_coils(k: Tensor, whitener: Tensor) -> Tensor:
    """Apply a ``[C, C]`` coil mixing to k-space along the coil axis ``-3``.

    ``k`` is complex ``[..., C, H, W]`` or real ``[B, 2C, H, W]`` with interleaved
    Re/Im; the result has the same layout and dtype. A ``[B, C, C]`` whitener mixes
    each row of a ``[B, C, H, W]`` batch with its own matrix.
    """
    coils = whitener.shape[-1]
    if torch.is_complex(k):
        z = k
    else:
        if k.shape[-3] % 2 != 0:
            raise ValueError(f"interleaved k-space needs an even channel count, got {k.shape[-3]}.")
        z = torch.complex(k[..., 0::2, :, :], k[..., 1::2, :, :])
    if z.shape[-3] != coils:
        raise ValueError(
            f"whitener is {coils}x{coils}, but the k-space carries {z.shape[-3]} coils."
        )
    if whitener.dim() == 3 and (z.dim() != 4 or z.shape[0] != whitener.shape[0]):
        raise ValueError(
            f"a [B, C, C] whitener of {whitener.shape[0]} rows needs [B, C, H, W] k-space, "
            f"got {tuple(z.shape)}."
        )
    if coil_native.on_device(z, whitener):
        mixed = coil_native.mix(whitener, z)
    elif whitener.dim() == 3:  # autograd or half precision: the extension's op takes neither
        mixed = torch.einsum("bij,bjhw->bihw", whitener.to(z.dtype), z)
    else:
        mixed = torch.einsum("ij,...jhw->...ihw", whitener.to(z.dtype), z)
    if torch.is_complex(k):
        return mixed
    return torch.stack([mixed.real, mixed.imag], dim=-3).flatten(-4, -3).to(k.dtype)


def unit_coil_rss(maps: Tensor, *, coil_dim: int = -3, eps: float = 1e-8) -> Tensor:
    """Complex coil maps rescaled per pixel to ``sum_c |s_c|^2 == 1``.

    The convention (and ``eps`` floor) of ``coil_sensitivity.estimate_smaps_from_measurement``.
    A basis change ``M -> A M`` does not keep a map unit-RSS, so a whitened or unwhitened
    map is renormalised: ``unit(A unit(B S)) == unit(A B S)``.
    """
    if coil_native.on_device(maps):
        return coil_native.unit_rss(maps, coil_dim, eps)
    # Autograd or half precision: the extension's op takes neither.
    return maps / torch.sqrt((maps.abs() ** 2).sum(dim=coil_dim, keepdim=True) + eps)


def whitened_noise_sigma(kspace_scale: Tensor) -> Tensor:
    """``[B]`` complex noise std of whitened k-space: unit in raw units, ``1 / kspace_scale``."""
    return torch.as_tensor(kspace_scale).reshape(-1).to(torch.float32).reciprocal()


def _whitened_owner(kspace_scale: Tensor, num_coils: int, dataset_type: str) -> Tensor:
    del num_coils, dataset_type  # identity covariance: any coil count, any scanner
    return whitened_noise_sigma(kspace_scale)


#: ``noise_sigma_source`` -> owner of its per-sample sigma; ``estimate`` supplies none.
_SIGMA_OWNERS: dict[str, Callable[[Tensor, int, str], Tensor]] = {
    "committed": committed_noise_sigma,
    "whitened": _whitened_owner,
}
#: The sigma at ``kspace_scale == 1`` per supplying source, for the synthetic forward probe.
_RAW_UNIT_SIGMA: dict[str, Callable[[], float]] = {
    "committed": committed_raw_sigma,
    "whitened": lambda: 1.0,
}
#: Every legal ``physics.data_consistency.noise_sigma_source``.
NOISE_SIGMA_SOURCES: frozenset[str] = frozenset({"estimate", *_SIGMA_OWNERS})


def supplies_noise_sigma(source: str) -> bool:
    """Whether ``source`` hands the DC layer a per-sample sigma; an unknown source raises."""
    if source not in NOISE_SIGMA_SOURCES:
        raise ValueError(
            f"noise_sigma_source={source!r} is not one of {sorted(NOISE_SIGMA_SOURCES)}."
        )
    return source in _SIGMA_OWNERS


def raw_unit_noise_sigma(source: str) -> float:
    """The sigma ``source`` supplies at ``kspace_scale == 1``; raises for a non-supplying source."""
    if not supplies_noise_sigma(source):
        raise ValueError(f"noise_sigma_source={source!r} supplies no noise level.")
    return _RAW_UNIT_SIGMA[source]()


def measurement_noise_sigma(
    source: str, kspace_scale: Tensor, num_coils: int, dataset_type: str
) -> Tensor | None:
    """Per-sample ``[B]`` complex noise std in the normalised k-space's units, or None.

    Args:
        source: The arm's ``noise_sigma_source``; ``estimate`` returns None.
        kspace_scale: ``[B]`` (or scalar) scale the loader divided the raw k-space by.
        num_coils: Coils in the served k-space (``committed`` requires the M4Raw four).
        dataset_type: The arm's ``data.dataset_type`` (``committed`` requires M4Raw).

    Raises:
        ValueError: on an unknown source, or on data the committed matrix does not describe.
    """
    if not supplies_noise_sigma(source):
        return None
    return _SIGMA_OWNERS[source](kspace_scale, num_coils, dataset_type)


def declared_coil_count(measurement: Tensor, out_channels: int) -> int:
    """The coils the model declares (``out_channels`` real, Re/Im interleaved), checked against ``measurement``.

    Raises:
        ValueError: when the measurement carries another coil count than the model predicts.
    """
    declared = (int(out_channels) + 1) // 2
    served = measurement.shape[1] if torch.is_complex(measurement) else (measurement.shape[1] + 1) // 2
    if served != declared:
        raise ValueError(
            f"the measurement carries {served} coils, but the model declares {declared} "
            f"(out_channels={out_channels}); the noise level is set for the declared coils."
        )
    return declared


def anchor_map_phase(maps: Tensor, acs_kspace: Tensor) -> Tensor:
    """Rotate each pixel's coil-map vector so the ACS image combines to a real, positive value.

    ``maps`` and ``acs_kspace`` are complex ``[B, C, H, W]``; ``acs_kspace`` is the
    k-space restricted to the ACS box. The anchor ``a = sum_c conj(S_c) ifft2c(acs)_c``
    is invariant to a coil permutation or a unitary coil mixing applied to both, so the
    returned ``S * exp(i angle(a))`` fixes the per-pixel phase an estimator leaves free.
    """
    if maps.shape != acs_kspace.shape:
        raise ValueError(
            f"maps {tuple(maps.shape)} and acs_kspace {tuple(acs_kspace.shape)} must match."
        )
    anchor = (maps.conj() * ifft2c(acs_kspace)).sum(dim=-3, keepdim=True)
    return maps * torch.exp(1j * torch.angle(anchor)).to(maps.dtype)


__all__ = [
    "NOISE_SIGMA_SOURCES",
    "anchor_map_phase",
    "declared_coil_count",
    "measurement_noise_sigma",
    "probe_coil_maps",
    "raw_unit_noise_sigma",
    "supplies_noise_sigma",
    "unit_coil_rss",
    "whiten_coils",
    "whitened_noise_sigma",
    "zca_whitener",
]


def probe_coil_maps(coils: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    """``[coils, H, W]`` distinct smooth unit-RSS maps for synthetic forward probes; all-ones maps
    would make the SENSE combine a plain coil sum."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=device),
        torch.linspace(-1.0, 1.0, width, device=device),
        indexing="ij",
    )
    theta = torch.arange(coils, device=device, dtype=torch.float32) * (2 * math.pi / coils)
    cy, cx = theta.sin()[:, None, None], theta.cos()[:, None, None]
    maps = torch.polar(
        torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2)), math.pi * (cx * xx + cy * yy)
    )
    return unit_coil_rss(maps)
