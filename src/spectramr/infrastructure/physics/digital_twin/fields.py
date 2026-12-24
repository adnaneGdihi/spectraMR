"""B0 and B1 field simulators and the GRE flip-angle modulation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.digital_twin.grid import normalised_grid
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand, per_sample_randn

# ──────────────────────────────────────────────────────────────────────
# Simulated Artifact Functions (affect BOTH anatomy and markers)
# ──────────────────────────────────────────────────────────────────────


def simulate_b0_inhomogeneity(
    kspace: torch.Tensor,
    im_size: tuple[int, int],
    strength: float = 0.3,
    device: torch.device | None = None,
    external_b0_field: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Simulate B0 field inhomogeneity: spatially-varying phase + dropout.

    Models two coupled artefacts:

    * **Phase modulation**: image-space phase ramp from the polynomial
      field map (geometric distortion at long TE).
    * **Magnitude dropout**: where the field gradient is large, intra-voxel
      dephasing reduces the signal magnitude. Modelled as
      :math:`s(\mathbf{r}) \propto \exp(-\|\nabla \phi(\mathbf{r})\|^2 / \sigma^2)`
      so smooth-field regions are unaffected and steep-gradient regions
      lose signal (Bernstein 2004 Ch. 13).

    Without the dropout term the function is pure phase: ``|out|`` then
    equals ``|kspace|`` up to floating-point noise, hiding the artefact
    from magnitude reconstructions.

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        im_size: Image dimensions.
        strength: Field strength (0=none, 1=severe). Drives both the
            phase amplitude AND the dropout depth.
        device: Target device.

    Returns:
        k-space with B0-induced phase + signal-dropout ``[B, C, H, W]``.
    """
    H, W = im_size
    if device is None:
        device = kspace.device
    B = kspace.shape[0]

    if external_b0_field is not None:
        # REAL B0 drives the phase modulation (VF real-reference seam). Normalise
        # the measured field's spatial structure to the [-1, 1] phase convention
        # (scaled by ``strength``, matching the random path's magnitude).
        fm = external_b0_field.to(device=device, dtype=torch.float32)
        if fm.dim() == 5:
            fm = fm[..., fm.shape[-1] // 2]
        if fm.dim() == 3:
            fm = fm.unsqueeze(1)
        if fm.shape[-2:] != (H, W):
            fm = F.interpolate(fm, size=(H, W), mode="bilinear", align_corners=False)
        if fm.shape[0] != B:
            fm = fm[:1].expand(B, -1, -1, -1)
        fm = fm - fm.mean(dim=(-2, -1), keepdim=True)
        scale = fm.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
        field_map = (fm / scale) * float(strength)
    else:
        Y, X = normalised_grid(H, W, device)
        coeffs = per_sample_randn(B, 6, device=device) * strength
        field_map = (
            coeffs[:, 0].view(B, 1, 1, 1) * X.unsqueeze(0).unsqueeze(0) ** 2
            + coeffs[:, 1].view(B, 1, 1, 1) * Y.unsqueeze(0).unsqueeze(0) ** 2
            + coeffs[:, 2].view(B, 1, 1, 1)
            * X.unsqueeze(0).unsqueeze(0)
            * Y.unsqueeze(0).unsqueeze(0)
            + coeffs[:, 3].view(B, 1, 1, 1) * X.unsqueeze(0).unsqueeze(0)
            + coeffs[:, 4].view(B, 1, 1, 1) * Y.unsqueeze(0).unsqueeze(0)
            + coeffs[:, 5].view(B, 1, 1, 1)
        )

    image = ifft2c(kspace)
    phase = torch.exp(1j * math.pi * field_map)

    # Magnitude dropout from intra-voxel dephasing where the field
    # gradient is large. The raw per-pixel gradient is ~1/H of the
    # polynomial peak (sub-1e-4 in absolute terms), so we normalise
    # it to [0, 1] before plugging into the exponential — this lets
    # ``strength`` directly control how aggressively the hot-spots
    # drop signal regardless of grid resolution.
    fm = field_map  # [B, 1, H, W]
    grad_y = fm[..., 1:, :] - fm[..., :-1, :]
    grad_x = fm[..., :, 1:] - fm[..., :, :-1]
    grad_y = torch.nn.functional.pad(grad_y, (0, 0, 0, 1))
    grad_x = torch.nn.functional.pad(grad_x, (0, 1, 0, 0))
    grad_sq = grad_y.pow(2) + grad_x.pow(2)
    grad_norm = grad_sq / grad_sq.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    # strength=1 -> peak dropout factor of exp(-4) = 0.018 at the
    # worst hot-spot. Lower strength scales the depth linearly.
    dropout_scale = 4.0 * float(strength)
    dropout = torch.exp(-dropout_scale * grad_norm)  # in (e^{-4}, 1]
    image_distorted = image * phase * dropout.to(image.dtype)
    return fft2c(image_distorted)


def gre_flip_modulation(kappa: torch.Tensor, nominal_alpha: float) -> torch.Tensor:
    """Long-TR (TR >> T1) GRE signal ratio ``sin(kappa * alpha) / sin(alpha)`` for a B1+ scale ``kappa``."""
    return torch.sin(nominal_alpha * kappa) / math.sin(nominal_alpha)


def simulate_b1_bias_field(
    image: torch.Tensor,
    im_size: tuple[int, int],
    strength: float = 0.2,
    nominal_alpha: float = math.pi / 2,
    *,
    b0_T: float | None = None,  # noqa: N803
) -> torch.Tensor:
    r"""Simulate B1+ transmit field inhomogeneity via flip-angle modulation.

    Models the *transmit* B1+ spatial non-uniformity that corrupts the
    effective flip angle across the FOV.  The signal modulation follows
    the Ernst steady-state relationship:

    .. math::

        \text{modulation}(\mathbf{r}) =
            \frac{\sin(\alpha \cdot B_1^+(\mathbf{r}))}
                 {\sin(\alpha)}

    where :math:`B_1^+(\mathbf{r})` is a smooth spatial efficiency map
    (1.0 = nominal flip angle achieved).

    This replaces a naive multiplicative bias with a physically correct
    non-linear intensity modulation that captures the sin(α) relationship
    between flip angle and transverse magnetization.

    Args:
        image: Complex image ``[B, C, H, W]``.
        im_size: Image dimensions ``(H, W)``.
        strength: B1+ non-uniformity strength (0=uniform, 1=severe).
        nominal_alpha: Nominal flip angle in radians (default π/2).

    Returns:
        Image with B1+ transmit modulation ``[B, C, H, W]``.
    """  # noqa: RUF002
    H, W = im_size
    device = image.device
    B = image.shape[0]

    # Scale B1+ inhomogeneity with B0.
    # At low field the transmit field is much more uniform: empirically
    # the deviation scales roughly as (B0/3.0)^0.8 (Bernstein 2004 Ch. 27).
    # We use 0.7 to match low-field T1/T2 measurements at 0.3 T (M4Raw).
    if b0_T is not None and b0_T > 0:
        b0_scale = (float(b0_T) / 3.0) ** 0.7
        strength = float(strength) * b0_scale

    Y, X = normalised_grid(H, W, device)

    # Generate smooth B1+ efficiency map via random low-frequency modes, one per subject.
    r = per_sample_rand(B, 4, 1, 1, 1, device=device)
    freq_x, freq_y = r[:, 0] * 2, r[:, 1] * 2
    phase_x, phase_y = r[:, 2] * 2 * math.pi, r[:, 3] * 2 * math.pi

    # B1+ efficiency map: 1.0 = nominal, deviation controlled by strength
    b1_plus = 1.0 + strength * (
        torch.cos(freq_x * math.pi * X.unsqueeze(0).unsqueeze(0) + phase_x)
        * torch.cos(freq_y * math.pi * Y.unsqueeze(0).unsqueeze(0) + phase_y)
    )
    b1_plus = b1_plus.clamp(min=0.3, max=1.7)

    # Ernst-correct modulation: sin(α·B1+) / sin(α)  # noqa: RUF003
    sin_nominal = math.sin(nominal_alpha)
    if abs(sin_nominal) < 1e-8:
        # Degenerate flip angle, fall back to linear
        return image * b1_plus

    return image * gre_flip_modulation(b1_plus, nominal_alpha)
