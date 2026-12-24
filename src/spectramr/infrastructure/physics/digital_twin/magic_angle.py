"""Magic-angle T2 enhancement of fibrous tissue."""

from __future__ import annotations

import math

import torch

from spectramr.infrastructure.physics.digital_twin.grid import normalised_axis


def _anatomy_support(
    image: torch.Tensor,
    foreground_mask: torch.Tensor | None = None,
    rel_threshold: float = 0.05,
) -> torch.Tensor:
    """Binary support of the anatomy — the voxels that actually carry signal.

    Returns ``[B, H, W]`` in ``{0, 1}``. A voxel is in the support when its
    magnitude exceeds ``rel_threshold`` of the per-image peak. An optional
    ``foreground_mask`` (e.g. the complement of the fiducial-marker mask) is
    intersected in. An all-zero image degrades to the full FOV rather than to
    an empty support, so a degradation anchored on the support can never become
    a silent no-op (issue #223).
    """
    mag = image.abs()
    if mag.ndim == 4:
        mag = mag.amax(dim=1)  # [B, H, W] — signal in ANY channel counts
    peak = mag.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
    support = (mag > rel_threshold * peak).float()

    # A support *inferred* from a degenerate (all-zero) image would make every
    # support-anchored patch a no-op — the exact failure mode #223 documents.
    # Fall back to the whole FOV. This rescues the inference ONLY; it must run
    # before the mask is applied, because a caller-supplied mask is an explicit
    # instruction and overriding it would itself be a silent fallback (#9).
    empty = support.flatten(1).sum(-1) < 1.0  # [B]
    # Unconditional where: same result, no host sync on bool(empty.any()).
    support = torch.where(empty.view(-1, 1, 1), torch.ones_like(support), support)

    if foreground_mask is not None:
        fg = foreground_mask.to(dtype=support.dtype, device=support.device)
        if fg.ndim == 4:
            fg = fg.squeeze(1)  # [B|1, H, W]
        support = support * fg  # an empty mask means "nowhere" — honour it
    return support


# Upper bound on collagen patches per sample.
_MAGIC_ANGLE_MAX_PATCHES = 64


def simulate_magic_angle(
    image: torch.Tensor,
    im_size: tuple[int, int],
    te: float = 20.0,
    t2_base: float = 10.0,
    t2_magic: float = 30.0,
    collagen_fraction: float = 0.05,
    *,
    tissue_class: str = "msk",
    foreground_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Simulate the magic angle effect on ordered-structure T2.

    In tendons, ligaments, and cartilage with ordered collagen, the
    dipolar interaction vanishes at exactly :math:`\theta = 54.7^{\circ}`
    (the "magic angle"), causing focal T2 prolongation that mimics pathology.

    .. math::

        T_{2,\text{eff}} = T_{2,\text{base}}
            + (T_{2,\text{magic}} - T_{2,\text{base}})
              \exp\bigl(-10\,|3\cos^2\theta - 1|\bigr)

    Signal modulation:

    .. math::

        S_{\text{boost}} = \frac{e^{-TE / T_{2,\text{eff}}}}{e^{-TE / T_{2,\text{base}}}}

    Applied in image-space **before** FFT.

    Args:
        image: Complex image ``[B, C, H, W]``.
        im_size: Image dimensions ``(H, W)``.
        te: Echo time in ms.
        t2_base: Baseline T2 for ordered collagen in ms.
        t2_magic: Maximum T2 at the magic angle in ms.
        collagen_fraction: Approximate fraction of FOV containing collagen.
        tissue_class: Anatomy class for the input. ``"msk"`` (default)
            applies the effect as in the legacy implementation; for any
            other value (e.g. ``"brain"``, ``"abdomen"``) the function
            is a no-op because the magic-angle phenomenon requires
            ordered collagen and is irrelevant outside MSK protocols
            (Fullerton, Cameron, Ord 1985).
        foreground_mask: Optional ``[B|1, 1, H, W]`` real mask of
            anatomy support; when supplied the random collagen patches
            are intersected with the mask so they don't hit synthetic
            markers placed in air or the FOV background.

    Returns:
        Image with magic angle T2 modulation ``[B, C, H, W]``.
    """
    if tissue_class != "msk":
        # No magic-angle effect for non-MSK tissue.
        return image

    H, W = im_size
    device = image.device
    B = image.shape[0]

    # Both fields are separable: the orientation varies along W only, the ellipse test per axis.
    xs = normalised_axis(W, device)
    ys = normalised_axis(H, device)
    # Patch centres are sampled from the anatomy support, so a patch always modulates signal (#223).
    support = _anatomy_support(image, foreground_mask)  # [B, H, W] in {0, 1}

    radius_scale = 1.0 + 2.0 * max(0.0, collagen_fraction - 0.05)
    ry_mean, rx_mean = 0.07 * radius_scale, 0.105 * radius_scale
    # Ellipse area in normalised [-1, 1]^2 coords; the FOV itself has area 4.
    avg_patch_area = math.pi * ry_mean * rx_mean

    # One fixed block of uniforms per sample (freq, phase, then centre/ry/rx per patch slot), so
    # a sample's draws depend on neither B, its position in the batch, nor the other samples.
    u = torch.rand(B, 2 + 3 * _MAGIC_ANGLE_MAX_PATCHES, device=device)
    freq = (u[:, 0] * 3 + 1).view(B, 1, 1)
    phase = (u[:, 1] * 2 * math.pi).view(B, 1, 1)
    # Random smooth orientation field (radians), range [-pi/2, pi/2], shape [B, 1, W].
    theta = math.pi / 2 * torch.sin(freq * math.pi * xs.view(1, 1, W) + phase)

    # Patches needed to cover `collagen_fraction` OF THE SUPPORT, per sample.
    support_frac = support.mean(dim=(-2, -1)).clamp(min=1e-3).double()
    n_patches = (collagen_fraction * support_frac * 4.0 / avg_patch_area).round()
    n_patches = n_patches.clamp(1, _MAGIC_ANGLE_MAX_PATCHES)
    n_slots = int(n_patches.max())  # the one host sync: sizes the patch-slot axis
    # Centres by inverse-CDF sampling over the support voxels (multinomial on support + 1e-12).
    cdf = (support.reshape(B, -1) + 1e-12).cumsum(dim=1)
    idx = torch.searchsorted(cdf, u[:, 2 : 2 + n_slots] * cdf[:, -1:], right=True)
    idx = idx.clamp(max=H * W - 1)
    # Pixel index -> normalised [-1, 1] coordinate (matches xs/ys above).
    cy = 2.0 * (idx // W).float() / max(H - 1, 1) - 1.0
    cx = 2.0 * (idx % W).float() / max(W - 1, 1) - 1.0
    r0 = 2 + _MAGIC_ANGLE_MAX_PATCHES
    ry = (u[:, r0 : r0 + n_slots] * 0.1 + 0.02) * radius_scale
    r0 += _MAGIC_ANGLE_MAX_PATCHES
    rx = (u[:, r0 : r0 + n_slots] * 0.15 + 0.03) * radius_scale
    active = torch.arange(n_slots, device=device).view(1, n_slots) < n_patches.view(B, 1)
    slot = (B, n_slots, 1, 1)
    dx2 = ((xs.view(1, 1, 1, W) - cx.view(slot)) / rx.view(slot)) ** 2  # [B, n, 1, W]
    dy2 = ((ys.view(1, 1, H, 1) - cy.view(slot)) / ry.view(slot)) ** 2  # [B, n, H, 1]
    inside = ((dx2 + dy2) < 1.0) & active.view(slot)  # [B, n, H, W]
    # Fibres exist only where there is tissue.
    col_mask = inside.any(dim=1).float() * support  # [B, H, W]

    # Dipolar interaction term, exp(-3*d) rather than exp(-10*d): the macroscopic band
    # around 54.7° is narrow (Fullerton 1985), but at exp(-10*d) fewer than 1% of
    # collagen pixels see the T2 boost, too few for a demonstrative simulator.
    dipolar = torch.abs(3.0 * torch.cos(theta) ** 2 - 1.0)
    t2_eff = t2_base + (t2_magic - t2_base) * torch.exp(-3.0 * dipolar)

    # Signal boost relative to baseline decay; the baseline is a host scalar (no H2D copy).
    signal_boost = torch.exp(-te / t2_eff) / math.exp(-te / t2_base)

    # Apply only to collagen regions
    modulation = 1.0 + (signal_boost - 1.0) * col_mask  # [B, H, W]
    modulation = modulation.unsqueeze(1)  # [B, 1, H, W]

    return image * modulation
