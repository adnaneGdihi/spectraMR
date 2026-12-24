"""Synthetic corner fiducial markers and the embedder that places them in an anatomy image."""

from __future__ import annotations

import torch
import torch.nn as nn

from spectramr.core.quantile import robust_quantile as _robust_quantile
from spectramr.infrastructure.physics.digital_twin.grid import normalised_grid

# ──────────────────────────────────────────────────────────────────────
# Marker Builders
# ──────────────────────────────────────────────────────────────────────


def _build_corner_gaussians(
    im_size: tuple[int, int],
    offset: float,
    sigma: float,
) -> torch.Tensor:
    """Build 4-corner isotropic Gaussian markers.

    Each Gaussian is placed at ``(±offset, ±offset)`` in normalised
    ``[-1, 1]`` coordinates and has width controlled by *sigma*.

    Args:
        im_size: Image dimensions ``(H, W)``.
        offset: Fractional offset from centre (0.8 → near corners).
        sigma: Gaussian width in normalised coordinates.

    Returns:
        Complex marker template ``[1, 1, H, W]``.
    """
    H, W = im_size
    Y, X = normalised_grid(H, W, "cpu")

    marker = torch.zeros(H, W, dtype=torch.float32)
    for cx, cy in [
        (-offset, -offset),
        (-offset, offset),
        (offset, -offset),
        (offset, offset),
    ]:
        marker += torch.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / sigma)

    marker = marker / marker.max().clamp(min=1e-8)
    marker_complex = torch.complex(marker, torch.zeros_like(marker))
    return marker_complex.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


def _build_corner_crosses(
    im_size: tuple[int, int],
    offset: float,
    arm_length: float = 0.06,
    arm_width: float | None = None,
) -> torch.Tensor:
    """Build 4-corner crosshair fiducial markers.

    Each marker is a thin ``+``-shaped cross at ``(±offset, ±offset)``
    in normalised ``[-1, 1]`` coordinates.  The sharp edges produce
    broadband k-space energy, useful for verifying k-space integrity
    (e.g. point-spread function, truncation artifacts).

    Args:
        im_size: Image dimensions ``(H, W)``.
        offset: Fractional offset from centre (0.8 → near corners).
        arm_length: Half-length of crosshair arms in normalised coords.
        arm_width: Half-width of crosshair arms in normalised coords.
            When ``None`` (default), set to one grid step
            (``2 / min(H, W)``) so the cross is always at least one
            pixel wide; a fixed width can fall below one pixel and give an
            all-zero marker.

    Returns:
        Complex marker template ``[1, 1, H, W]``.
    """
    H, W = im_size
    if arm_width is None:
        # 2/min(H,W) is exactly one grid step in normalised coords.
        arm_width = 2.0 / float(min(H, W))
    Y, X = normalised_grid(H, W, "cpu")

    marker = torch.zeros(H, W, dtype=torch.float32)
    for cx, cy in [
        (-offset, -offset),
        (-offset, offset),
        (offset, -offset),
        (offset, offset),
    ]:
        dx = (X - cx).abs()
        dy = (Y - cy).abs()
        horizontal = (dx <= arm_length) & (dy <= arm_width)
        vertical = (dy <= arm_length) & (dx <= arm_width)
        marker = torch.where(horizontal | vertical, torch.ones_like(marker), marker)

    marker = marker / marker.max().clamp(min=1e-8)
    marker_complex = torch.complex(marker, torch.zeros_like(marker))
    return marker_complex.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


_MARKER_BUILDERS = {
    "gaussian": _build_corner_gaussians,
    "cross": _build_corner_crosses,
    "none": None,  # No markers (for evaluation/diagnostics)
}


# ──────────────────────────────────────────────────────────────────────
# Robust quantile (torch.quantile size guard)
# ──────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────
# Fiducial Embedder
# ──────────────────────────────────────────────────────────────────────


class CornerFiducialEmbedder(nn.Module):
    """Embeds fiducial markers in the FOV corners (signal-free air).

    Supports two marker shapes via ``marker_type``:
      - ``"gaussian"``: smooth isotropic blobs (good for sub-pixel tracking)
      - ``"cross"``:    sharp crosshair patterns (good for k-space QC)

    Markers are placed strictly in the background so they do not destroy
    anatomical signal.  Amplitude is normalised to match grey-matter
    intensity (75th percentile) to prevent gradient saturation.

    Args:
        im_size: Image dimensions ``(H, W)``.
        corner_offset: Fractional offset from edge (0.8 = 80% from centre).
        sigma: Gaussian width in normalised coordinates (gaussian only).
        arm_length: Cross arm half-length (cross only).
        arm_width: Cross arm half-width (cross only).
        marker_type: ``"gaussian"`` or ``"cross"``.
        learnable: If ``True``, marker parameters are trainable.
    """

    def __init__(
        self,
        im_size: tuple[int, int] = (256, 256),
        corner_offset: float = 0.8,
        sigma: float = 0.03,
        arm_length: float = 0.06,
        arm_width: float | None = None,
        marker_type: str = "gaussian",
        learnable: bool = False,
        per_channel_marker_prior: bool = False,
    ) -> None:
        super().__init__()
        self.im_size = im_size
        self.corner_offset = corner_offset
        self.marker_type = marker_type
        # When True, the multi-contrast embedder returns marker_prior at the
        # per-channel intensity that was embedded; False keeps the global-intensity
        # prior that older VF loss heads expect.
        self.per_channel_marker_prior = per_channel_marker_prior

        if marker_type not in _MARKER_BUILDERS:
            raise ValueError(
                f"Unknown marker_type={marker_type!r}. Valid: {list(_MARKER_BUILDERS)}"
            )

        if marker_type == "none":
            marker_template = torch.zeros(1, 1, *im_size)
        elif marker_type == "gaussian":
            marker_template = _build_corner_gaussians(im_size, corner_offset, sigma)
        else:
            marker_template = _build_corner_crosses(im_size, corner_offset, arm_length, arm_width)

        if learnable:
            self.marker_template = nn.Parameter(marker_template)
        else:
            # Rebuilt from the configuration and size, so it is not checkpoint state.
            self.register_buffer("marker_template", marker_template, persistent=False)

        mask = (marker_template.abs() > 0.01 * marker_template.abs().max()).float()
        self.register_buffer("marker_mask", mask, persistent=False)

    def forward(
        self,
        anatomy: torch.Tensor,
        coil_sensitivities: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed markers into anatomy with contrast-matched amplitude.

        Handles three cases:
          - Single-coil / single-contrast (C=1): uniform marker scaling.
          - Multi-contrast (C>1, no coil_sensitivities): per-contrast
            intensity scaling using each channel's 75th percentile.
          - Multi-coil (C>1, coil_sensitivities provided): marker is
            modulated by each coil's spatial sensitivity S_i so that
            the embedded signal is S_i * marker (physically correct).

        Args:
            anatomy: Complex image [B, C, H, W] (may be motion-corrupted).
            coil_sensitivities: Optional [1, C, H, W] or [B, C, H, W]
                complex coil sensitivity maps.  When provided, markers
                are multiplied by S_i for each coil.

        Returns:
            joint_image: Anatomy + markers [B, C, H, W].
            marker_prior: Ideal marker (contrast-scaled) [1, 1, H, W].
        """
        B, C, H, W = anatomy.shape  # noqa: RUF059
        marker_t = self.marker_template  # [1, 1, H, W] complex

        if coil_sensitivities is not None:
            # ── Multi-coil: marker * S_i for each coil ──
            rss = torch.sqrt((anatomy.abs() ** 2).sum(dim=1, keepdim=True) + 1e-8)
            # _robust_quantile: a multi-coil 3-D/5-D RSS volume can exceed torch's
            # 2**24 reduced-dim cap.
            tissue_intensity = _robust_quantile(rss.float(), 0.75) * 2.0
            marker_scaled = marker_t * tissue_intensity  # [1, 1, H, W]
            marker_per_coil = marker_scaled * coil_sensitivities  # [B, C, H, W]
            joint_image = anatomy + marker_per_coil
        elif C > 1:
            # ── Multi-contrast: per-channel intensity scaling ──
            # One vectorised quantile across channels; a per-channel loop host-syncs per call.
            per_chan_intensity = (
                _robust_quantile(anatomy.abs().float().reshape(B, C, -1), 0.75, dim=-1) * 2.0
            )  # [B, C]
            scale = per_chan_intensity.view(B, C, 1, 1).to(marker_t.dtype)
            # Per-channel embedded marker — broadcast (1, 1, H, W) marker_t.
            joint_image = anatomy + marker_t * scale
            # Per-channel marker_prior lets callers compare against the right
            # per-channel target; otherwise the prior is global-intensity.
            if getattr(self, "per_channel_marker_prior", False):
                # [B, C, H, W] per-channel prior, matches what was embedded.
                marker_scaled = marker_t * scale
            else:
                tissue_intensity = per_chan_intensity.mean()
                marker_scaled = marker_t * tissue_intensity
        else:
            # ── Single-coil / single-contrast (original behaviour) ──
            tissue_intensity = _robust_quantile(anatomy.abs().float(), 0.75) * 2.0
            marker_scaled = marker_t * tissue_intensity
            joint_image = anatomy + marker_scaled.expand_as(anatomy)

        return joint_image, marker_scaled
