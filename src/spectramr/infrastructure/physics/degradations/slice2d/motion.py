"""2-D motion kernels: rigid (D6), pulsatile (D7), drift (D29), sudden (D30), random (D31).

Each runs on spectramr_io through ``call_native``; the signatures are those of the torch kernels
they replaced. Drift, sudden and random motion displace the object by ``d(k_y)`` px along readout
while phase-encode line ``k_y`` is acquired (a per-line Fourier shift); the schedule differs: a
linear ramp, a single step, i.i.d. jitter.
"""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations._common import _ensure_complex
from spectramr.infrastructure.physics.degradations.native_call import (
    NativeDomain,
    call_native,
    native_axis,
)

__all__ = [
    "degrade_pulsatile_motion",
    "degrade_random_motion",
    "degrade_sudden_motion",
    "degrade_translation_drift",
]


@native_axis("pulsatile_motion", domain=NativeDomain.COMPLEX)
def degrade_pulsatile_motion(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_amplitude_px: float = 9.0,
    base_freq_hz: float = 1.2,
    tr_s: float = 0.5,
    n_phase_bins: int = 16,
) -> torch.Tensor:
    """D7: cardiac-like radial deformation, rendered on ``n_phase_bins`` poses.

    Each PE line sees the pulsation at its own time ``k_y * tr_s`` (sampled once per TR, so it
    aliases as in an ungated scan); peak displacement ``theta * max_amplitude_px``.
    """
    if float(theta) <= 0.0:
        return _ensure_complex(x)
    return call_native(
        "pulsatile_motion", x, theta, seed,
        max_amplitude_px=max_amplitude_px, base_freq_hz=base_freq_hz, tr_s=tr_s,
        n_phase_bins=n_phase_bins,
    )  # fmt: skip


@native_axis("translation_drift", domain=NativeDomain.COMPLEX)
def degrade_translation_drift(
    x: torch.Tensor, theta: float, seed: int = 0, max_drift_px: float = 10.0
) -> torch.Tensor:
    """D29: coherent linear readout drift, ``-theta*max_drift_px`` to ``+theta*max_drift_px``."""
    if float(theta) <= 0.0:
        return _ensure_complex(x)
    return call_native("translation_drift", x, theta, seed, max_drift_px=max_drift_px)


@native_axis("sudden_motion", domain=NativeDomain.COMPLEX)
def degrade_sudden_motion(
    x: torch.Tensor, theta: float, seed: int = 0, max_shift_px: float = 12.0
) -> torch.Tensor:
    """D30: one abrupt readout shift of ``theta*max_shift_px`` from the k-space centre line on."""
    if float(theta) <= 0.0:
        return _ensure_complex(x)
    return call_native("sudden_motion", x, theta, seed, max_shift_px=max_shift_px)


@native_axis("random_motion", domain=NativeDomain.COMPLEX)
def degrade_random_motion(
    x: torch.Tensor, theta: float, seed: int = 0, max_shift_px: float = 3.0
) -> torch.Tensor:
    """D31: i.i.d. uniform readout jitter of up to ``theta*max_shift_px`` per PE line."""
    if float(theta) <= 0.0:
        return _ensure_complex(x)
    return call_native("random_motion", x, theta, seed, max_shift_px=max_shift_px)


@native_axis("rigid_motion", domain=NativeDomain.COMPLEX)
def _delegate_rigid_motion(
    x: torch.Tensor,
    theta: float,
    seed: int = 0,
    max_translation_px: float = 10.0,
    max_translation: float | None = None,
    max_rotation: float | None = None,
) -> torch.Tensor:
    """D6: per-PE-line SE(2) pose, translation ``theta*max_translation_px`` px, rotation ``0.1 theta`` rad.

    ``max_translation`` and ``max_rotation`` override those two; ``max_translation`` with a
    non-default ``max_translation_px`` raises. A ``None`` override is not sent.
    """
    given = {"max_translation": max_translation, "max_rotation": max_rotation}
    given = {k: v for k, v in given.items() if v is not None}
    return call_native(
        "rigid_motion", x, theta, seed, max_translation_px=max_translation_px, **given
    )
