"""K-space motion models: rigid, periodic, random-shot and Fourier-mode elastic."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.digital_twin.grid import normalised_grid
from spectramr.infrastructure.physics.fft_ops import centred_freqs, fft2c, ifft2c
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand

# ──────────────────────────────────────────────────────────────────────
# Motion Simulators (affect ONLY anatomy, NOT markers)
# ──────────────────────────────────────────────────────────────────────


def simulate_rigid_motion_kspace(
    kspace: torch.Tensor,
    max_translation: float = 5.0,
    max_rotation: float = 0.05,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply rigid-body motion as per-PE-line image-space resampling + k-space shift.

    Motion is parameterised by an SE(2) pose
    :math:`\\boldsymbol{\\theta}_t = (R_t, \\mathbf{t}_t)` that evolves
    across the acquisition. Pose number ``t`` is associated with the
    phase-encode line ``k_y = t``. The forward model is

    .. math::

        \\mathbf{y}[k_y] = \\mathcal{F}_x\\!\\bigl(R(\\theta_{k_y})\\,
            \\mathbf{x}\\bigr)[k_y] \\, e^{-2\\pi i \\mathbf{k} \\cdot
            \\mathbf{t}_{k_y}},

    so each PE line sees a different pose --- this is what produces
    ghosting, ringing and blur, distinct from a global translation that
    a reconstructor recovers exactly.

    Translation is applied via the standard Fourier shift theorem;
    rotation is *not* a k-space phase ramp and must be done by
    resampling the image at each PE-line's rotation angle. To avoid
    rotating the entire image H times we discretise the rotation
    schedule into ``n_poses`` evenly-spaced poses across the
    acquisition and gather PE lines from the corresponding rotated
    k-space cube.

    Args:
        kspace: Complex k-space of anatomy ONLY ``[B, C, H, W]``.
        max_translation: Max per-line shift in pixels (uniform per-line draw).
        max_rotation: Max per-line rotation in radians.
        generator: Optional ``torch.Generator`` for deterministic draws.
            When ``None`` the global RNG is used (preserves legacy behaviour).

    Returns:
        Motion-corrupted k-space ``[B, C, H, W]``.
    """
    H, W = kspace.shape[-2], kspace.shape[-1]
    device = kspace.device
    B, C = kspace.shape[0], kspace.shape[1]

    # --- Per-PE-line translation (Fourier shift theorem) ---
    # One row of draws per sample, so sample b's trajectory does not depend on B.
    n_poses = min(8, H)
    draws = per_sample_rand(B, 2 * H + n_poses, generator=generator, device=device) * 2 - 1
    dx = draws[:, :H] * max_translation
    dy = draws[:, H : 2 * H] * max_translation

    kx = centred_freqs(W, device).view(1, 1, 1, -1)  # [1, 1, 1, W]
    ky = centred_freqs(H, device).view(1, 1, -1, 1)  # [1, 1, H, 1]
    dx = dx.view(B, 1, H, 1)
    dy = dy.view(B, 1, H, 1)
    trans_phase = torch.exp(-1j * 2 * math.pi * (kx * dx + ky * dy))  # [B, 1, H, W]

    # --- Per-PE-line rotation (image-space resample, gather by line) ---
    # Line k_y sees pose (R_p, t_ky): rotate the object, take that pose's line, then apply
    # the line's own translation phase. Translating first would rotate every line's
    # translation together with its neighbours'.
    if max_rotation <= 0.0:
        return kspace * trans_phase

    # Discretise into a small number of poses so we don't rotate the
    # image H times. 8 poses captures the dominant ghost spectrum and
    # keeps the cost bounded.
    thetas = draws[:, 2 * H :] * max_rotation

    image = ifft2c(kspace)  # [B, C, H, W]

    # Build [B*n_poses] affine matrices for the n_poses rotation set.
    cos_t = torch.cos(thetas).view(B * n_poses)
    sin_t = torch.sin(thetas).view(B * n_poses)
    affine = torch.zeros(B * n_poses, 2, 3, device=device, dtype=image.real.dtype)
    affine[:, 0, 0] = cos_t
    affine[:, 0, 1] = -sin_t
    affine[:, 1, 0] = sin_t
    affine[:, 1, 1] = cos_t

    img_rep = image.repeat_interleave(n_poses, dim=0)  # [B*n_poses, C, H, W]
    grid = F.affine_grid(affine, img_rep.shape, align_corners=False)
    rot_real = F.grid_sample(
        img_rep.real, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    rot_imag = F.grid_sample(
        img_rep.imag, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    rotated = torch.complex(rot_real, rot_imag).view(B, n_poses, C, H, W)

    # Transform each rotated copy to k-space and gather the PE lines that
    # were acquired during that pose.
    rotated_k = fft2c(rotated.reshape(B * n_poses, C, H, W)).view(B, n_poses, C, H, W)

    # Map each PE line (0..H-1) to its pose index (0..n_poses-1) and
    # gather along the pose axis (dim=1 of [B, n_poses, C, H, W]).
    line_to_pose = torch.linspace(0, n_poses - 1e-6, H, device=device).long()  # [H]
    gather_idx = line_to_pose.view(1, 1, 1, H, 1).expand(B, 1, C, H, W)
    gathered = torch.gather(rotated_k, dim=1, index=gather_idx)  # [B, 1, C, H, W]
    return gathered.squeeze(1) * trans_phase


def simulate_periodic_motion(
    kspace: torch.Tensor,
    amplitude: float = 3.0,
    frequency: float = 2.0,
) -> torch.Tensor:
    """Simulate respiratory/cardiac periodic motion.

    Models periodic bulk motion during k-space acquisition.  Each PE
    line acquires at a different respiratory phase, resulting in a
    sinusoidal displacement pattern that causes ghosting artefacts.

    The ghost spacing in the PE direction equals ``FOV / frequency``.

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        amplitude: Peak displacement in pixels.
        frequency: Number of motion cycles during the acquisition.

    Returns:
        Motion-corrupted k-space ``[B, C, H, W]``.
    """
    H, W = kspace.shape[-2], kspace.shape[-1]
    device = kspace.device

    # Sinusoidal displacement per PE line
    pe_idx = torch.linspace(0, 1, H, device=device)
    displacement = amplitude * torch.sin(2 * math.pi * frequency * pe_idx)
    # displacement: [H] → phase per PE line

    # Phase ramp along readout for each PE line
    kx = centred_freqs(W, device).view(1, 1, 1, -1)
    dx = displacement.view(1, 1, -1, 1)  # [1, 1, H, 1]

    phase_shift = torch.exp(-1j * 2 * math.pi * kx * dx)
    return kspace * phase_shift


def simulate_random_shot_motion(
    kspace: torch.Tensor,
    max_shift: float = 2.0,
) -> torch.Tensor:
    """Simulate random inter-shot (per-line) motion.

    Each k-space line is acquired at a slightly different position due
    to involuntary patient movement.  This produces broadband ghosting
    that does not have the periodic structure of respiratory motion.

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        max_shift: Maximum per-line shift in pixels.

    Returns:
        Motion-corrupted k-space ``[B, C, H, W]``.
    """
    H, W = kspace.shape[-2], kspace.shape[-1]
    device = kspace.device
    B = kspace.shape[0]

    # Random displacement per PE line (different per batch element)
    dx = (torch.rand(B, H, device=device) * 2 - 1) * max_shift  # [B, H]

    kx = centred_freqs(W, device).view(1, 1, -1)  # [1, 1, W]
    dx = dx.unsqueeze(-1)  # [B, H, 1]

    phase_shift = torch.exp(-1j * 2 * math.pi * kx * dx)  # [B, H, W]

    # Expand to match kspace channels
    C = kspace.shape[1]
    phase_shift = phase_shift.unsqueeze(1).expand(-1, C, -1, -1)  # [B, C, H, W]
    return kspace * phase_shift


def simulate_elastic_motion(
    kspace: torch.Tensor,
    im_size: tuple[int, int],
    num_modes: int = 4,
    amplitude: float = 2.0,
    displacement_out: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Simulate non-rigid elastic deformation (e.g. brain pulsation).

    Generates a smooth displacement field from random low-frequency
    Fourier modes and applies it via ``grid_sample`` in image space,
    then transforms back to k-space.

    Args:
        kspace: Complex k-space ``[B, C, H, W]``.
        im_size: Image dimensions ``(H, W)``.
        num_modes: Number of random Fourier modes for the displacement field.
        amplitude: Peak displacement in pixels.
        displacement_out: When given, receives ``"px"``: the applied displacement ``[B, 2, H, W]``
            (x, y) in pixels, so a caller can score motion recovery against ground truth.

    Returns:
        Elastically deformed k-space ``[B, C, H, W]``.
    """
    H, W = im_size
    device = kspace.device
    B = kspace.shape[0]

    # Generate smooth displacement field via random Fourier modes
    Y, X = normalised_grid(H, W, device)

    # One fixed block of uniforms per sample (freq_x, freq_y, phase, amp per mode), so a sample's
    # field depends on neither B, its position in the batch, nor the other samples.
    u = torch.rand(B, num_modes, 4, device=device)
    disp_x = torch.zeros(B, H, W, device=device)
    disp_y = torch.zeros(B, H, W, device=device)
    for m in range(num_modes):
        freq_x, freq_y, phase, amp = (u[:, m, i].view(B, 1, 1) for i in range(4))
        freq_x, freq_y, phase, amp = (
            freq_x * 3,
            freq_y * 3,
            phase * 2 * math.pi,
            amp * amplitude / H,
        )
        disp_x += amp * torch.sin(
            freq_x * math.pi * X.unsqueeze(0) + freq_y * math.pi * Y.unsqueeze(0) + phase
        )
        disp_y += amp * torch.cos(
            freq_x * math.pi * X.unsqueeze(0) - freq_y * math.pi * Y.unsqueeze(0) + phase
        )

    # Build sampling grid
    grid_y = Y.unsqueeze(0).expand(B, -1, -1) + disp_y
    grid_x = X.unsqueeze(0).expand(B, -1, -1) + disp_x
    grid = torch.stack([grid_x, grid_y], dim=-1)  # [B, H, W, 2]
    if displacement_out is not None:
        # grid units span [-1, 1] over N pixels, so one unit is (N - 1) / 2 pixels.
        displacement_out["px"] = torch.stack(
            [disp_x * (W - 1) / 2.0, disp_y * (H - 1) / 2.0], dim=1
        )

    # Apply in image space (handle complex via real/imag split)
    image = ifft2c(kspace)
    # grid_sample needs the grid in the image's precision (float64 for complex128 k-space).
    grid = grid.to(image.real.dtype)
    warped_real = F.grid_sample(
        image.real, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    warped_imag = F.grid_sample(
        image.imag, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    warped_image = torch.complex(warped_real, warped_imag)

    return fft2c(warped_image)


_MOTION_SIMULATORS = {
    "rigid": simulate_rigid_motion_kspace,
    "periodic": simulate_periodic_motion,
    "random_shot": simulate_random_shot_motion,
    "elastic": simulate_elastic_motion,
}
