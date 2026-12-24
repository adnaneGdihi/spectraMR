"""Image-space geometric distortions: B0 readout shift and gradient non-linearity."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.digital_twin.grid import normalised_grid
from spectramr.infrastructure.physics.per_sample_rng import per_sample_randn
from spectramr.infrastructure.physics.spherical_harmonics import _build_2d_polynomial_basis

# ──────────────────────────────────────────────────────────────────────
# Image-Space Physical Degradations (apply BEFORE FFT)
# ──────────────────────────────────────────────────────────────────────


#: BW_FE / BW_PE per sequence: 0 means no phase-encode shift.
_B0_PE_BANDWIDTH_DIVISOR: dict[str, float] = {"spin_warp": 0.0, "epi": 8.0}


def simulate_b0_geometric_distortion(
    image: torch.Tensor,
    im_size: tuple[int, int],
    dwell_time: float = 1e-5,
    b0_strength: float = 0.3,
    return_field: bool = False,
    external_b0_field: torch.Tensor | None = None,
    sequence: str = "spin_warp",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Simulate B0-induced geometric distortion via voxel shifting.

    Uses a Halbach-informed 2nd-order polynomial field model (cf. Koolstra
    et al., MAGMA 2021) to produce realistic B0 inhomogeneity patterns.

    .. math::

        \Delta x_{\text{FE}} = \frac{\Delta B_0}{\text{BW}_{\text{pixel,FE}}}
        \quad
        \Delta y_{\text{PE}} = \frac{\Delta B_0}{\text{BW}_{\text{pixel,PE}}}

    ``sequence`` sets the phase-encode bandwidth. In Cartesian spin-warp and
    TSE every phase-encode step is a separate excitation (or a refocused echo)
    acquired at the same echo time, so off-resonance accrues no phase across
    phase-encode lines: the PE bandwidth is effectively infinite and the shift
    is along readout only (``"spin_warp"``, the default). In EPI the
    phase-encode lines are read in one echo train, so the PE bandwidth is far
    lower than the readout bandwidth and the PE shift dominates (``"epi"``,
    modelled here as ``BW_PE = BW_FE / 8``).

    The field pattern is a 2nd-order polynomial (dominant Halbach mode)
    plus low-frequency manufacturing perturbations:

    .. math::

        \Delta B_0(x,y) = c_0 + c_1 x + c_2 y + c_3 x^2 + c_4 y^2 + c_5 xy
            + \epsilon(x,y)

    Args:
        image: Complex image ``[B, C, H, W]``.
        im_size: Image dimensions ``(H, W)``.
        dwell_time: ADC dwell time in seconds.
        b0_strength: Severity multiplier (0→1). At 1.0, produces ~600 Hz
            peak offset (matching centre-slice Halbach magnet). Ignored when
            ``external_b0_field`` is supplied.
        external_b0_field: Optional REAL B0 field map ``[B,H,W]`` / ``[B,1,H,W]``
            (Hz). When given, it is applied verbatim (resized/broadcast to
            ``im_size``) instead of the synthetic Halbach field — so the VF
            field-scoring grades the model against a real off-resonance pattern
            (its spatial structure + magnitude), not a random simulation.
        sequence: ``"spin_warp"`` (readout-only shift) or ``"epi"``. Raises on
            any other value.

    Returns:
        Geometrically distorted image ``[B, C, H, W]``. When ``return_field`` is
        True, instead returns ``(distorted_image, b0_map, shift_y_pixels)`` where
        ``b0_map`` is the applied B0 field in Hz ``[B, H, W]`` and
        ``shift_y_pixels`` is the PE-axis pixel displacement field (all zeros
        for ``"spin_warp"``) — the reference an EPI tracker is expected to recover.
    """
    if sequence not in _B0_PE_BANDWIDTH_DIVISOR:
        raise ValueError(
            f"sequence must be one of {sorted(_B0_PE_BANDWIDTH_DIVISOR)}; got {sequence!r}."
        )
    H, W = im_size
    device = image.device
    B = image.shape[0]
    rdt = image.real.dtype

    Y, X = normalised_grid(H, W, device, rdt)

    if external_b0_field is not None:
        # ── REAL B0 field (VF real-reference seam) ───────────────────
        # Apply a measured/derived B0 map verbatim instead of the synthetic
        # Halbach polynomial. The scoring then grades the model against a REAL
        # off-resonance pattern (its spatial structure + magnitude), not a
        # randomly-simulated one. Accept [B,H,W] or [B,1,H,W], any resolution.
        b0_map = external_b0_field.to(device=device, dtype=rdt)
        if b0_map.dim() == 4:
            b0_map = b0_map.squeeze(1)
        if b0_map.dim() == 2:
            b0_map = b0_map.unsqueeze(0)
        if b0_map.shape[-2:] != (H, W):
            b0_map = F.interpolate(
                b0_map.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
            ).squeeze(1)
        if b0_map.shape[0] != B:
            b0_map = b0_map[:1].expand(B, -1, -1)
    else:
        # ── Halbach-informed synthetic B0 field map ──────────────────
        # 6-coefficient 2nd-order polynomial (Koolstra model)
        # Peak B0 offset in Hz: 600 Hz at b0_strength=1.0 (centre-slice Halbach)
        peak_hz = 600.0 * b0_strength

        # One row of draws per sample (6 coefficients, then the perturbation grid), so a
        # subject's field does not depend on the batch size.
        h_lo, w_lo = max(2, H // 16), max(2, W // 16)
        draws = per_sample_randn(B, 6 + h_lo * w_lo, device=device, dtype=rdt)
        coeffs = draws[:, :6]
        field = (
            coeffs[:, 0].view(B, 1, 1) * 0.05  # constant offset
            + coeffs[:, 1].view(B, 1, 1) * X.unsqueeze(0) * 0.1  # linear x
            + coeffs[:, 2].view(B, 1, 1) * Y.unsqueeze(0) * 0.1  # linear y
            + coeffs[:, 3].view(B, 1, 1) * X.unsqueeze(0) ** 2  # quadratic x²
            + coeffs[:, 4].view(B, 1, 1) * Y.unsqueeze(0) ** 2  # quadratic y²
            + coeffs[:, 5].view(B, 1, 1) * X.unsqueeze(0) * Y.unsqueeze(0) * 0.3  # xy
        )  # [B, H, W]

        # Normalise to target peak offset
        field = field - field.mean(dim=(-2, -1), keepdim=True)
        field_max = field.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
        field = field / field_max * peak_hz * 0.8  # [B, H, W] in Hz

        # Add low-frequency perturbation (manufacturing imperfections)
        noise_low = draws[:, 6:].view(B, 1, h_lo, w_lo)
        noise_up = F.interpolate(noise_low, size=(H, W), mode="bicubic", align_corners=False)
        noise_up = noise_up.squeeze(1)  # [B, H, W]
        noise_max = noise_up.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
        noise_up = noise_up / noise_max * peak_hz * 0.2
        b0_map = field + noise_up  # [B, H, W]

    # ── Compute pixel displacements along FE and PE axes ─────────────
    # Frequency-encode (readout) bandwidth per pixel
    bw_fe = 1.0 / (W * dwell_time)  # Hz/pixel

    # BW_PE / BW_FE; zero for spin-warp, whose PE bandwidth is infinite.
    shift_x_pixels = readout_offset_px(b0_map, bw_fe)  # FE displacement [B, H, W]
    shift_y_pixels = b0_map * (_B0_PE_BANDWIDTH_DIVISOR[sequence] / bw_fe)  # PE [B, H, W]

    # ── Build sampling grid with 2-axis displacement ─────────────────
    grid_y = Y.unsqueeze(0).expand(B, -1, -1)  # [B, H, W]
    grid_x = X.unsqueeze(0).expand(B, -1, -1)

    # One pixel is 2 / (N - 1) in align_corners=True grid coordinates.
    grid_x_shifted = grid_x + shift_x_pixels * (2.0 / max(W - 1, 1))
    grid_y_shifted = grid_y + shift_y_pixels * (2.0 / max(H - 1, 1))

    grid = torch.stack([grid_x_shifted, grid_y_shifted], dim=-1)  # [B, H, W, 2]

    # Warp real and imaginary parts separately
    warped_real = F.grid_sample(
        image.real, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    warped_imag = F.grid_sample(
        image.imag, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    distorted = torch.complex(warped_real, warped_imag)
    if return_field:
        return distorted, b0_map, shift_y_pixels
    return distorted


#: Grid size at which ``severity`` was calibrated (~5% FOV at 7e-5); the displacement is
#: a fraction of the FOV at every grid size.
_GNL_REFERENCE_GRID = 256


def simulate_gradient_nonlinearity(
    image: torch.Tensor,
    im_size: tuple[int, int],
    severity: float = 2e-6,
    max_order: int = 3,
    sh_coefficients: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Simulate gradient non-linearity via spherical harmonic displacement.

    Real MRI gradient coils produce fields that deviate from linearity,
    especially at the FOV periphery.  The displacement field is modelled
    using a 2D polynomial (spherical harmonic) basis up to ``max_order``,
    which captures barrel, pincushion, and asymmetric distortions observed
    in clinical systems:

    .. math::

        \Delta\mathbf{r}(x, y) = \sum_{p+q \le L}
            c_{pq}^{(x,y)} \, x^p y^q

    When ``sh_coefficients`` are not provided, random coefficients are
    generated with amplitude controlled by ``severity``, producing
    physically plausible distortion patterns (including the classic
    :math:`\alpha r^2` barrel/pincushion as a special case of the
    2nd-order terms).

    Applied in image-space **before** FFT.

    Args:
        image: Complex image ``[B, C, H, W]``.
        im_size: Image dimensions ``(H, W)``.
        severity: Distortion strength when generating random coefficients.
        max_order: Maximum SH polynomial order (3 = cubic distortion).
        sh_coefficients: Optional ``[2, K]`` tensor of pre-computed
            spherical harmonic coefficients for (dx, dy) displacement.
            K must equal the number of basis functions for ``max_order``.
            If None, random coefficients are generated.

    Returns:
        Spatially warped image ``[B, C, H, W]``.
    """
    H, W = im_size
    device = image.device
    B = image.shape[0]

    # Build polynomial basis
    basis = _build_2d_polynomial_basis((H, W), max_order, device=device)  # [M, K]
    K = basis.shape[1]

    if sh_coefficients is not None:
        if sh_coefficients.shape[-1] != K:
            raise ValueError(
                f"sh_coefficients has {sh_coefficients.shape[-1]} terms but "
                f"max_order={max_order} requires {K} basis functions."
            )
        coeffs = sh_coefficients.to(device)  # [2, K]
    else:
        # Generate random coefficients; zero the constant term (index 0)
        # to prevent global translation, emphasise higher-order distortion.
        # The basis is in normalised [-1, 1] coordinates, so the coefficient scale must
        # not depend on the grid: severity is calibrated at a 256 grid and fixed there.
        scale = severity * _GNL_REFERENCE_GRID
        coeffs = torch.randn(2, K, device=device) * scale
        # Order 0 is a translation and order 1 (basis columns 1, 2: y, x) a gradient
        # scale/shear error; neither is non-linearity, so only order >= 2 is kept.
        coeffs[:, :3] = 0.0

    # Evaluate displacement fields
    rdt = image.real.dtype
    dx = (basis @ coeffs[0]).reshape(H, W).to(rdt)  # [H, W]
    dy = (basis @ coeffs[1]).reshape(H, W).to(rdt)  # [H, W]

    # Base grid in [-1, 1]
    Y, X = normalised_grid(H, W, device, rdt)

    x_warped = (X + dx).clamp(-1, 1)
    y_warped = (Y + dy).clamp(-1, 1)

    grid = torch.stack(
        [
            x_warped.unsqueeze(0).expand(B, -1, -1),
            y_warped.unsqueeze(0).expand(B, -1, -1),
        ],
        dim=-1,
    )  # [B, H, W, 2]

    warped_real = F.grid_sample(
        image.real, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    warped_imag = F.grid_sample(
        image.imag, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return torch.complex(warped_real, warped_imag)


def readout_offset_px(hz: torch.Tensor, bw_hz_per_px: float) -> torch.Tensor:
    """Readout off-resonance offset ``df / BW_px`` in px (Haacke et al. 1999, ch. 20).

    b0_geometric_distortion pulls back ``out(r) = x(r + df / BW_px)``, so content moves by minus
    this offset; metal_artifact forward-maps each source by the same minus.
    """
    return hz / bw_hz_per_px
