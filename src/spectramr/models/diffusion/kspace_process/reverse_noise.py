"""Reverse-step noise and the forward-noise schedule helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from spectramr.models.diffusion.kspace_process.paired import paired_magnitude

if TYPE_CHECKING:
    from torch import Tensor


def inject_reverse_step_noise(
    x0: Tensor,
    sigma: float,
    generator: torch.Generator,
    exclude_support: Tensor | None = None,
) -> Tensor:
    """Add σ-scaled Gaussian reverse-step noise from a dedicated generator (C6).

    One shared implementation for every reverse loop (the three
    ``PhysicsInformedColdDiffusion`` modes and the inference strategy's own
    loop) so σ means the same thing on every path. The draw happens on the CPU
    generator's stream and is then moved to ``x0``'s device, so the noise
    sequence is identical across devices; global RNG state is never touched.

    ``exclude_support`` (the observed / data-consistent support) zeroes the
    noise there, so σ>0 can never violate data consistency on measured lines.
    Callers gate on ``sigma > 0`` — at σ=0 no generator exists and no draw
    happens, so the deterministic path is bit-for-bit unchanged.
    """  # noqa: RUF002
    noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype, device="cpu").to(x0.device)
    if exclude_support is not None:
        noise = noise * (1.0 - exclude_support)
    return x0 + sigma * noise


#: Training-time ("hot") forward noise schedules: name -> f(t) in [0, 1] with
#: sigma_t = forward_noise_sigma * f(t). Both vanish at t = 0, so the clean level stays clean.
FORWARD_NOISE_SCHEDULES: dict[str, Any] = {
    "linear_t": lambda t, horizon: t / horizon,
    "sqrt_t": lambda t, horizon: torch.sqrt(t / horizon),
}


def validate_forward_noise(sigma: float, schedule: str) -> tuple[float, str]:
    """Fail-loud validation of ``model.model_kwargs.forward_noise_*`` (non-negotiable 3)."""
    value = float(sigma)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"forward_noise_sigma must be finite and >= 0, got {sigma!r}.")
    if schedule not in FORWARD_NOISE_SCHEDULES:
        raise ValueError(
            f"Unknown forward_noise_schedule {schedule!r}. "
            f"Valid: {sorted(FORWARD_NOISE_SCHEDULES)}."
        )
    return value, schedule


def validate_forward_noise_exclusive(forward_sigma: float, sampler_sigma: float) -> None:
    """Refuse both reverse-side noise knobs at once: one owner of the reverse-step noise."""
    if float(forward_sigma) > 0 and float(sampler_sigma) > 0:
        raise ValueError(
            "forward_noise_sigma > 0 and sampler_sigma > 0 both inject noise into the reverse "
            "trajectory; declare one. forward_noise_sigma re-noises the unmeasured bins the "
            "denoiser sees, sampler_sigma perturbs the reverse step after data consistency."
        )


def forward_noise_levels(sigma: float, schedule: str, t: Tensor, num_timesteps: int) -> Tensor:
    """Per-sample noise level ``sigma_t`` (relative), ``[B]``, for timesteps ``t``."""
    horizon = float(max(int(num_timesteps) - 1, 1))
    fraction = FORWARD_NOISE_SCHEDULES[schedule](t.to(torch.float32), horizon)
    return float(sigma) * fraction


def hot_noise_increment(x: Tensor, measured: Tensor, level: Tensor, eps: Tensor) -> Tensor:
    """``level * RMS(x over measured bins) * eps`` on the unmeasured bins, zero elsewhere.

    The scale is the RMS of the measured coefficients of ``x`` per sample, detached, so
    sigma is relative to the data and therefore comparable across contrasts. Real-stacked
    ``x`` holds (Re, Im) channel pairs: its per-entry power is doubled so the complex power
    matches, and each real entry gets ``1/sqrt(2)`` of the complex std.
    """
    with torch.no_grad():
        xd = x.detach()
        power = paired_magnitude(xd) ** 2 if torch.is_complex(xd) else 2.0 * xd * xd
        known = measured.detach().expand_as(power).to(power.dtype)
        rms = ((power * known).flatten(1).sum(1) / known.flatten(1).sum(1).clamp_min(1.0)).sqrt()
        factor = 1.0 if torch.is_complex(x) else 1.0 / math.sqrt(2.0)
        # One real-valued coefficient map, so the full-size complex tensor is touched once.
        coef = (level.to(rms) * rms).view(-1, 1, 1, 1) * factor * (1.0 - known.to(rms.dtype))
    return eps * coef.to(eps.real.dtype)
