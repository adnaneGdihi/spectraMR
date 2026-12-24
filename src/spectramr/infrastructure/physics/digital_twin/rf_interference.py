"""RF interference artefacts: spike noise, RF zipper and crosstalk."""

from __future__ import annotations

import math

import torch

from spectramr.infrastructure.physics.emi_degradation import add_readout_tones
from spectramr.infrastructure.physics.fft_ops import centred_freqs, fft2c, ifft2c
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand


def simulate_spike_noise(
    kspace: torch.Tensor,
    probability: float = 0.01,
    spike_amplitude: float = 5.0,
) -> torch.Tensor:
    """Simulate RF spike noise (zipper artefact) in k-space.

    Random high-intensity points in k-space caused by RF interference.
    In image space these appear as sinusoidal stripe (zipper) patterns
    across the entire FOV, affecting both anatomy and markers equally.

    A spike is one event in time, so it lands on the same k-space sample in
    every receive coil; its complex value differs per coil. The amplitude is
    relative to each sample's own RMS over its coils.

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        probability: Per-sample-point probability of a spike.
        spike_amplitude: Relative amplitude of spikes vs signal RMS.

    Returns:
        k-space with spike noise ``[B, C, H, W]``.
    """
    if kspace.dim() != 4:
        raise ValueError(f"simulate_spike_noise expects [B, C, H, W], got {tuple(kspace.shape)}")
    return _add_kspace_spikes(kspace, probability, spike_amplitude)


def simulate_spike_noise_volume(
    kspace: torch.Tensor,
    probability: float = 0.01,
    spike_amplitude: float = 5.0,
) -> torch.Tensor:
    """:func:`simulate_spike_noise` on a 3-D k-space ``[B, C, D, H, W]``.

    A spike is one ``(kz, ky, kx)`` sample, shared by every coil; its amplitude is relative
    to each sample's RMS over coils and the whole 3-D k-space.
    """
    if kspace.dim() != 5:
        raise ValueError(
            f"simulate_spike_noise_volume expects [B, C, D, H, W], got {tuple(kspace.shape)}"
        )
    return _add_kspace_spikes(kspace, probability, spike_amplitude)


def _add_kspace_spikes(
    kspace: torch.Tensor, probability: float, spike_amplitude: float
) -> torch.Tensor:
    B, C, *grid = kspace.shape
    signal_rms = (
        kspace.abs()
        .pow(2)
        .mean(dim=tuple(range(1, kspace.dim())), keepdim=True)
        .sqrt()
        .clamp(min=1e-8)
    )
    # One row of draws per sample, so sample b does not depend on the batch size.
    n = math.prod(grid)
    draws = per_sample_rand(B, n + 2 * C * n, device=kspace.device)
    spike_mask = (draws[:, :n] < probability).view(B, 1, *grid).float()
    # Box-Muller turns the uniform draws into the complex Gaussian spike values.
    u1 = draws[:, n : n + C * n].clamp(min=1e-12).view(B, C, *grid)
    u2 = draws[:, n + C * n :].view(B, C, *grid)
    spike_vals = (
        torch.sqrt(-2.0 * torch.log(u1)) * torch.exp(2j * math.pi * u2) / math.sqrt(2.0)
    ) * (signal_rms * spike_amplitude)

    return kspace + spike_mask * spike_vals


def simulate_rf_crosstalk(
    image: torch.Tensor,
    crosstalk_fraction: float = 0.05,
) -> torch.Tensor:
    """Simulate multi-slice RF crosstalk.

    In multi-slice acquisitions, imperfect RF pulse profiles cause
    signal from neighbouring slices to leak into the current slice. A single
    2-D slice has no neighbours, so this is an in-plane proxy: a fraction of
    the slice is replaced by a blurred copy of itself, ``(1 - f) x + f blur(x)``.
    The mix conserves the mean intensity; adding the blur on top would
    brighten the slice by ``f``. A through-plane model needs the depth axis.

    Args:
        image: Complex image ``[B, C, H, W]``.
        crosstalk_fraction: Fraction ``f`` of the slice replaced by the blur.

    Returns:
        Image with RF crosstalk ``[B, C, H, W]``.
    """
    # Gaussian PSF (sigma 2 px) as a k-space window: circular, per coil, no padding.
    sigma = 2.0
    k = fft2c(image)
    fy = centred_freqs(k.shape[-2], k.device).view(-1, 1)
    fx = centred_freqs(k.shape[-1], k.device).view(1, -1)
    blurred = ifft2c(k * torch.exp(-2.0 * math.pi**2 * sigma**2 * (fx**2 + fy**2)))
    f = float(crosstalk_fraction)
    return (1.0 - f) * image + f * blurred


# ──────────────────────────────────────────────────────────────────────
# K-Space RF Interference
# ──────────────────────────────────────────────────────────────────────


def simulate_rf_zipper(
    kspace: torch.Tensor,
    fe_location: float = 0.75,
    intensity_ratio: float = 0.15,
) -> torch.Tensor:
    r"""Simulate RF zipper artifact from continuous-wave interference.

    An external RF source (e.g. a fluorescent light, monitoring equipment)
    leaks into the receiver at a fixed frequency. In readout time that is a
    tone, so every PE line gains a complex exponential across all of its
    :math:`k_x` samples, with a phase that is not locked to the ADC clock:

    .. math::

        K[k_y, k_x] \mathrel{+}= A \, e^{j\phi(k_y)} \, e^{j 2\pi x_0 k_x}

    In image space this is a bright vertical line (zipper) at frequency-encode
    position :math:`x_0`, distinct from random data spikes. Adding the leak to
    a single :math:`k_x` column instead would be a plane wave across the whole
    FOV, not a line. The tone model is shared with the registry ``emi`` axis
    (:func:`~spectramr.infrastructure.physics.emi_degradation.add_readout_tones`).

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        fe_location: Image-space position of the zipper line along FE, as a
            fraction of the FOV (0 to 1, 0.5 is the centre column).
        intensity_ratio: RMS of the added interference relative to each
            sample's k-space RMS.

    Returns:
        k-space with zipper artifact ``[B, C, H, W]``.
    """
    W = kspace.shape[-1]
    position = torch.tensor([(fe_location - 0.5) * W], device=kspace.device)
    return add_readout_tones(
        kspace, position, torch.ones(1, device=kspace.device), float(intensity_ratio)
    )
