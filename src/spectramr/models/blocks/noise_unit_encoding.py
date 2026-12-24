"""Noise-unit encoding of the k-space a network reads: ``z = k / sigma``, then a magnitude map.

``sigma`` is the per-sample complex noise std (``E|n|^2 = sigma^2``) that
``coil_basis.measurement_noise_sigma`` owns, so white measurement noise encodes to unit
variance whatever the loader's percentile scale was. The magnitude map ``f`` is applied
with the phase preserved, as ``compress_kspace_log`` does: ``z -> f(|z|) z / |z|``.

``NETWORK_KSPACE_UNITS`` is the registry of ``(f, f^-1)`` pairs; ``none`` leaves the
k-space untouched and never reads ``sigma``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

#: Ceiling on an encoded modulus before inversion: ``expm1``/``sinh`` overflow float32 near 89,
#: the bound ``DECOMPRESS_MAGNITUDE_CEILING`` keeps for ``log1p`` k-space.
_INVERSE_CEILING = 30.0
_EPS = 1e-12

MagnitudeMap = Callable[[Tensor], Tensor]


def _identity(m: Tensor) -> Tensor:
    return m


def _expm1(m: Tensor) -> Tensor:
    return torch.expm1(m.clamp(max=_INVERSE_CEILING))


def _sinh(m: Tensor) -> Tensor:
    return torch.sinh(m.clamp(max=_INVERSE_CEILING))


#: ``model_kwargs.network_kspace_units`` -> ``(f, f^-1)`` on a non-negative modulus.
#: ``none`` maps to ``None``: no division by ``sigma`` at all.
NETWORK_KSPACE_UNITS: dict[str, tuple[MagnitudeMap, MagnitudeMap] | None] = {
    "none": None,
    "noise": (_identity, _identity),
    "noise_log1p": (torch.log1p, _expm1),
    "noise_asinh": (torch.asinh, _sinh),
}
#: Values whose magnitude map is not the identity: they bend k-space, so they need the
#: backbone to run in k-space (an ``ifft2c`` of a compressed plane is no image).
COMPRESSING_UNITS = frozenset({"noise_log1p", "noise_asinh"})
#: ``noise_sigma_source`` values that supply a per-sample sigma.
SIGMA_SOURCES = frozenset({"committed", "whitened"})


def _pair(units: str) -> tuple[MagnitudeMap, MagnitudeMap] | None:
    try:
        return NETWORK_KSPACE_UNITS[units]
    except KeyError:
        raise ValueError(
            f"network_kspace_units={units!r} is unknown. Valid: {sorted(NETWORK_KSPACE_UNITS)}."
        ) from None


def _per_sample(sigma: Tensor | None, k: Tensor, units: str) -> Tensor:
    """``sigma`` as ``[B, 1, ..., 1]`` against ``k``; raises when absent or misaligned."""
    if sigma is None:
        raise ValueError(
            f"network_kspace_units={units!r} needs the per-sample measurement_noise_sigma, "
            "and none reached the network (the diffusion strategy derives it from "
            "physics.data_consistency.noise_sigma_source)."
        )
    flat = sigma.reshape(-1)
    if flat.shape[0] not in (1, k.shape[0]):
        raise ValueError(
            f"measurement_noise_sigma has {flat.shape[0]} entries for a batch of {k.shape[0]}."
        )
    return flat.to(device=k.device, dtype=k.real.dtype).reshape(-1, *([1] * (k.dim() - 1)))


def _rescale(z: Tensor, fn: MagnitudeMap) -> Tensor:
    """``fn(|z|) z / |z|``: the modulus mapped, the phase kept; zero stays zero."""
    mag = z.abs()
    return z * (fn(mag) / mag.clamp_min(_EPS))


def network_input_is_scale_invariant(units: str) -> bool:
    """Whether the network reads ``k / sigma``, where a common k-space scale cancels."""
    return _pair(units) is not None


def encode_units(k: Tensor, sigma: Tensor | None, units: str) -> Tensor:
    """Complex ``[B, ...]`` k-space in the network's units; ``sigma`` is ``[B]`` or ``[1]``."""
    pair = _pair(units)
    if pair is None:
        return k
    z = k / _per_sample(sigma, k, units)
    return z if pair[0] is _identity else _rescale(z, pair[0])


def decode_units(z: Tensor, sigma: Tensor | None, units: str) -> Tensor:
    """Inverse of :func:`encode_units`: the network's output back in the k-space's units."""
    pair = _pair(units)
    if pair is None:
        return z
    k = z if pair[1] is _identity else _rescale(z, pair[1])
    return k * _per_sample(sigma, z, units)


__all__ = [
    "COMPRESSING_UNITS",
    "NETWORK_KSPACE_UNITS",
    "SIGMA_SOURCES",
    "decode_units",
    "encode_units",
    "network_input_is_scale_invariant",
]
