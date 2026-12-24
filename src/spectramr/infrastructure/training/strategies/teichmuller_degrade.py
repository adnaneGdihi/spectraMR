"""Degradation helpers of ``TeichmullerColdDiffusionStrategy``, split out of it."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.conformal_geometry import enforce_beltrami_constraint
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

__all__ = ["radial_beltrami_endpoint", "sfc_degrade"]


def radial_beltrami_endpoint(
    spatial: int, mu_t_max: float, *, device: torch.device
) -> torch.Tensor:
    """Spatially-varying μ_T field with ``|μ_T| ≤ mu_t_max < 1``.

    Magnitude grows radially from centre to edge and the phase winds
    with the polar angle, so the endpoint carries genuine spatial /
    phase structure (unlike a uniform real constant). The smooth
    ``tanh`` projection in :func:`enforce_beltrami_constraint`
    guarantees the unit-ball constraint.
    """
    ys = torch.linspace(-1.0, 1.0, spatial, device=device)
    xs = torch.linspace(-1.0, 1.0, spatial, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    radius = torch.sqrt(xx**2 + yy**2)
    angle = torch.atan2(yy, xx)
    # Unconstrained complex field: radial magnitude, angular phase.
    raw = radius.to(torch.complex64) * torch.exp(1j * angle.to(torch.complex64))
    return enforce_beltrami_constraint(raw, k_max=mu_t_max)


def sfc_degrade(image: torch.Tensor, mu_t: torch.Tensor) -> torch.Tensor:
    """Apply a ``μ_t``-parameterised k-space attenuation to ``image``.

    The SFC degradation severity scales with the local Beltrami
    magnitude ``|μ_t|``: k-space is multiplied by ``1 - |μ_t|`` after
    resampling ``|μ_t|`` to the image grid, so larger dilatation ⇒
    stronger high-frequency suppression. Round-trips go through the
    centred ``fft2c`` / ``ifft2c`` SSOT (never raw ``torch.fft`` on
    complex k-space).

    Args:
        image: ``[B, C, H, W]`` real (or interleaved-complex) tensor.
        mu_t: complex Beltrami map ``[H_mu, W_mu]`` for this step.
    """
    b, c, h, w = image.shape
    # |μ_t| in [0, 1) resampled to the image grid → a per-pixel
    # attenuation gate. Carries the schedule gradient (via μ_t) AND
    # multiplies the data (via k-space), so the loss is batch-dependent.
    mu_mag = mu_t.abs().to(image.dtype).view(1, 1, *mu_t.shape)
    gate = F.interpolate(mu_mag, size=(h, w), mode="bilinear", align_corners=False)
    attenuation = (1.0 - gate).clamp_min(0.0)  # [1, 1, H, W]

    # Flatten channels into the batch so each real channel is an odd
    # (=1) channel count: fft_ops then does a genuine real→complex
    # round-trip per channel, channel-shape-stable for any C parity
    # (the even-C interleaved-complex interpretation would otherwise
    # halve the channel count).
    flat = image.reshape(b * c, 1, h, w)
    kspace = fft2c(flat)  # complex [B*C, 1, H, W]
    kspace = kspace * attenuation
    degraded = ifft2c(kspace)
    return degraded.real.to(image.dtype).reshape(b, c, h, w)
