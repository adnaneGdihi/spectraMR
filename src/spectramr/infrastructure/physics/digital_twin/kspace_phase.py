"""K-space phase artefacts: Gibbs ringing, concomitant phase, chemical shift and eddy currents."""

from __future__ import annotations

import math

import torch

from spectramr.infrastructure.physics.fft_ops import centred_freqs, fft2c, ifft2c
from spectramr.infrastructure.physics.per_sample_rng import per_sample_randn


def simulate_gibbs_ringing(
    kspace: torch.Tensor,
    truncation_fraction: float = 0.85,
) -> torch.Tensor:
    """Simulate Gibbs ringing by truncating high-frequency k-space.

    Low-field MRI has limited gradient performance, causing effective
    k-space truncation. This produces ringing artifacts near sharp edges.

    ``truncation_fraction`` is the retained fraction of the **maximum
    k-space radius** — the corner of the grid, not the edge midpoint. The
    radius is therefore normalised by its own maximum (``sqrt(2)`` on the
    ``[-1, 1]^2`` grid) so that ``truncation_fraction = 1.0`` is a genuine
    identity.

    Comparing the un-normalised radius against the fraction would zero the
    k-space corners (1 - pi/4 = 21.5% of the samples) at 1.0 and leave a
    rel-L2 pedestal of 0.055 at theta=0 (issue #246).

    Args:
        kspace: Complex k-space [B, C, H, W].
        truncation_fraction: Retained fraction of the maximum k-space radius
            (1.0 = no truncation, exactly the identity).

    Returns:
        Truncated k-space [B, C, H, W].
    """
    if truncation_fraction >= 1.0:
        # Exact identity — never route through a float comparison that can
        # shave the corner samples off by an ulp.
        return kspace

    H, W = kspace.shape[-2], kspace.shape[-1]
    device = kspace.device

    # Normalised k in [-1, 1) on the fft2c grid, so the window is centred on DC.
    ky = (2.0 * centred_freqs(H, device)).view(1, 1, -1, 1)
    kx = (2.0 * centred_freqs(W, device)).view(1, 1, 1, -1)
    radius = torch.sqrt(kx**2 + ky**2) / math.sqrt(2.0)  # in [0, 1]

    window = (radius <= truncation_fraction).float()
    return kspace * window


def simulate_concomitant_phase(
    image: torch.Tensor,
    im_size: tuple[int, int],
    b0_T: float = 0.3,  # noqa: N803
    gradient_amplitudes_mT_per_m: float = 20.0,  # noqa: N803
    voxel_size_mm: float = 1.0,
    duration_ms: float = 5.0,
) -> torch.Tensor:
    r"""Maxwell concomitant-phase artefact (relevant at low field).

    The transverse component of the gradient field gives rise to a
    concomitant phase term :math:`\phi_c \propto G^2 / B_0` that is
    the dominant residual at :math:`B_0 < 1~\mathrm{T}` after shimming
    (Bernstein, King & Zhou 2004, Ch. 10). The phase grows
    quadratically off-axis and is *not* removed by standard
    first-order B0 shimming.

    Min1 (digital-twin review). The framework already has
    ``concomitant_phase_operator.py`` and
    ``maxwell_concomitant.py`` in ``infrastructure/physics/``; this
    function gives the digital twin a thin entry point at the
    severity-knob level the meta-evaluation harness expects.

    The added phase at position ``(x, y)`` along an axial slice is

    .. math::

        \phi_c(x, y) \;=\; \frac{\gamma\, G^2\, \tau}{8\, B_0}\,
            (x^2 + y^2)

    where :math:`\tau` is the duration in seconds, :math:`G` the
    peak gradient in T/m, and :math:`\gamma = 2\pi \cdot
    42.577~\mathrm{MHz/T}`.

    Args:
        image: Complex image ``[B, C, H, W]``.
        im_size: ``(H, W)``.
        b0_T: Main field strength in tesla.
        gradient_amplitudes_mT_per_m: Peak gradient amplitude in mT/m.
        voxel_size_mm: Isotropic voxel size; sets the physical extent
            of the FOV at the chosen ``im_size``.
        duration_ms: Phase-accrual interval in ms.

    Returns:
        Image with the concomitant phase applied ``[B, C, H, W]``.
    """
    H, W = im_size
    device = image.device
    if b0_T <= 0:
        raise ValueError(f"b0_T must be > 0; got {b0_T}.")

    # Physical FOV in metres.
    fov_y_m = H * voxel_size_mm * 1e-3
    fov_x_m = W * voxel_size_mm * 1e-3
    y_m = torch.linspace(-fov_y_m / 2, fov_y_m / 2, H, device=device).view(1, 1, H, 1)
    x_m = torch.linspace(-fov_x_m / 2, fov_x_m / 2, W, device=device).view(1, 1, 1, W)
    r2 = x_m**2 + y_m**2  # [1, 1, H, W]

    gamma = 2 * math.pi * GAMMA_BAR_HZ_PER_T  # rad / (s * T)
    g_t_per_m = gradient_amplitudes_mT_per_m * 1e-3
    tau_s = duration_ms * 1e-3
    phase = (gamma * g_t_per_m**2 * tau_s) / (8.0 * b0_T) * r2

    return image * torch.exp(1j * phase).to(image.dtype)


#: Fat-water chemical-shift difference (ppm): the one owner of the value, re-exported by
#: ``scanner_profile`` and read by every fat axis.
DEFAULT_CHI_PPM = 3.5


#: Proton gyromagnetic ratio gamma / 2 pi (Hz/T): the one owner for the twin and the registry axes.
GAMMA_BAR_HZ_PER_T = 42.577e6


def chemical_shift_pixels(
    b0_tesla: float, bw_per_pixel_hz: float, sigma_cs_ppm: float = DEFAULT_CHI_PPM
) -> float:
    """Fat-water displacement along readout in pixels: gamma/2pi * B0 * sigma_cs / BW_pixel."""
    if bw_per_pixel_hz <= 0:
        raise ValueError(f"bw_per_pixel_hz must be > 0; got {bw_per_pixel_hz}.")
    return GAMMA_BAR_HZ_PER_T * float(b0_tesla) * (sigma_cs_ppm * 1e-6) / float(bw_per_pixel_hz)


def simulate_chemical_shift(
    kspace: torch.Tensor,
    im_size: tuple[int, int],
    shift_pixels: float = 3.0,
    fat_fraction: float = 0.15,
    *,
    b0_T: float | None = None,  # noqa: N803
    bw_per_pixel_hz: float | None = None,
    sigma_cs_ppm: float = DEFAULT_CHI_PPM,
    fat_fraction_map: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Simulate fat-water chemical shift displacement.

    Fat and water have a ~3.5 ppm (``DEFAULT_CHI_PPM``) chemical shift, which displaces the
    fat signal by a few pixels along the frequency-encode direction.
    Modeled as a shifted copy of the image scaled by ``fat_fraction``.

    M3 (digital-twin review): when ``b0_T`` and ``bw_per_pixel_hz``
    are supplied, the displacement scales with field strength:

    .. math::

        \Delta x = \gamma\, B_0\, \sigma_{\mathrm{cs}} / \mathrm{BW}_{\mathrm{pixel}}

    with :math:`\gamma / 2\pi = 42.577~\mathrm{MHz/T}`. Hard-coding
    ``shift_pixels`` for every field strength (the prior behaviour)
    gives identical artefact at 0.3 T and 3 T, which is non-physical.

    If ``fat_fraction_map`` is provided, the multiplicative
    fat fraction is taken per-voxel from the map; otherwise the
    scalar ``fat_fraction`` is applied uniformly (the prior behaviour,
    which assumes every voxel contains 15% fat --- wrong for brain).

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        im_size: Image dimensions.
        shift_pixels: Fallback displacement in pixels along readout
            (last dim), used only when B0/bandwidth are not supplied.
        fat_fraction: Fallback scalar fraction of signal that is fat-like.
        b0_T: Optional main field strength in tesla. Together with
            ``bw_per_pixel_hz`` overrides ``shift_pixels``.
        bw_per_pixel_hz: Bandwidth per pixel along the readout axis.
        sigma_cs_ppm: Fat-water chemical shift in ppm (default ``DEFAULT_CHI_PPM``).
        fat_fraction_map: Optional ``[B|1, 1, H, W]`` (or broadcastable)
            real-valued spatial map of fat fraction. When given,
            overrides the scalar ``fat_fraction``.

    Returns:
        k-space with chemical shift artifact ``[B, C, H, W]``.
    """
    H, W = im_size  # noqa: RUF059
    device = kspace.device

    if b0_T is not None and bw_per_pixel_hz is not None and bw_per_pixel_hz > 0:
        shift_pixels = chemical_shift_pixels(b0_T, bw_per_pixel_hz, sigma_cs_ppm)

    # Phase ramp along readout for sub-pixel shift
    kx = centred_freqs(W, device).view(1, 1, 1, -1)
    phase_ramp = torch.exp(-1j * 2 * math.pi * kx * shift_pixels)

    # Chemical shift PARTITIONS the signal: a fraction `fat_fraction` of it resonates at
    # the fat frequency and is displaced along readout; the remaining water fraction is
    # not. Adding shifted fat on top of the FULL water signal would apply a
    # (1 + fat_fraction) gain at shift 0 and score the severity axis backwards.
    if fat_fraction_map is not None:
        # Apply the per-voxel fat fraction in image space then transform.
        image = ifft2c(kspace)
        ff_map = fat_fraction_map.to(image.dtype).to(device)
        fat_kspace = fft2c(image * ff_map) * phase_ramp
        water_kspace = fft2c(image * (1.0 - ff_map))
    else:
        fat_kspace = kspace * phase_ramp * fat_fraction
        water_kspace = kspace * (1.0 - fat_fraction)
    return water_kspace + fat_kspace


def simulate_eddy_current(
    kspace: torch.Tensor,
    strength: float = 0.1,
) -> torch.Tensor:
    """Simulate gradient-induced eddy current artifacts.

    Eddy currents from rapidly switching gradients cause a linear
    phase accumulation that varies with the PE line index, producing
    image shearing and ghosting.

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        strength: Phase accumulation magnitude (radians per line).

    Returns:
        k-space with eddy-current phase ``[B, C, H, W]``.
    """
    H = kspace.shape[-2]
    device = kspace.device

    # Linear + quadratic phase per PE line, u in [-1, 1) with u = 0 on the k-space centre
    # line, so the linear term is an exact PE shift of alpha pixels.
    line_idx = (2.0 * centred_freqs(H, device)).view(1, 1, -1, 1)
    B = kspace.shape[0]
    ab = per_sample_randn(B, 2, device=device).view(B, 2, 1, 1, 1)
    alpha = ab[:, 0] * strength
    beta = ab[:, 1] * strength * 0.5

    phase = alpha * line_idx + beta * line_idx**2
    return kspace * torch.exp(1j * math.pi * phase)
