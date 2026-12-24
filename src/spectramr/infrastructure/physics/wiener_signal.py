"""What the Wiener-gain DC derives from the measurement (local signal power, power floor),
and the keys that cache it for one reverse trajectory."""

from __future__ import annotations

import weakref

import torch
from torch import Tensor

__all__ = [
    "VALID_WIENER_FLOORS",
    "inputs_key",
    "local_signal_power",
    "relative_power_floor",
    "same_inputs",
]

#: Standard deviations of the local noise mean subtracted on top of it, so a
#: pure-noise neighbourhood rarely reads as signal (kept noise energy <= ~1% at C=1).
_NOISE_MARGIN_SIGMAS = 2.0

#: ``floor``: ``absolute`` bounds every power by ``eps``; ``relative`` by ``eps`` times the
#: sample's mean measured power, so scaling (y, k_hat, sigma) by c scales the output by c.
VALID_WIENER_FLOORS: frozenset[str] = frozenset({"absolute", "relative"})


def local_signal_power(y: Tensor, measured: Tensor, support: Tensor, sigma2: Tensor) -> Tensor:
    """``max(<|y|^2>_3x3 - (1 + z / sqrt(nC)) sigma^2, 0)`` over measured bins, ``[B, 1, H, W]``.

    ``|y|^2`` is averaged over the coils that measured each bin, then over the
    ``n`` measured bins of its 3x3 neighbourhood (``C`` coils each).
    """
    measured = measured.expand(y.shape)
    coil_power = (y.real.square() + y.imag.square()) * measured
    coils = measured.sum(dim=1, keepdim=True).to(coil_power.dtype)
    power = coil_power.sum(dim=1, keepdim=True) / coils.clamp_min(1)
    n = torch.nn.functional.avg_pool2d(support, 3, stride=1, padding=1) * 9.0
    local = torch.nn.functional.avg_pool2d(power * support, 3, stride=1, padding=1) * 9.0
    local = local / n.clamp_min(1.0)
    dof = (n * coils.clamp_min(1)).clamp_min(1.0)
    kappa = 1.0 + _NOISE_MARGIN_SIGMAS / dof.sqrt()
    return (local - kappa * sigma2).clamp_min(0.0)


def relative_power_floor(power: Tensor, support: Tensor, eps: float) -> Tensor:
    """``eps`` times the mean of ``power`` ``[B, 1, H, W]`` over ``support``, as ``[B, 1, 1, 1]``."""
    with torch.no_grad():
        total = (power * support).sum(dim=(-2, -1), keepdim=True)
        level = total / support.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        return (eps * level).clamp_min(torch.finfo(level.dtype).tiny)


def inputs_key(*tensors: Tensor) -> tuple:
    """Identity and in-place version of each tensor, for the per-trajectory caches."""
    return tuple((weakref.ref(t), t._version) for t in tensors)


def same_inputs(key: tuple | None, *tensors: Tensor) -> bool:
    """Whether ``key`` (from :func:`inputs_key`) names these tensors, unchanged."""
    return (
        key is not None
        and len(key) == len(tensors)
        and all(
            ref() is t and version == t._version
            for (ref, version), t in zip(key, tensors, strict=True)
        )
    )
