"""Marker-anchoring prior projection for the virtual-fiducial strategies."""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn as nn


class MarkerPriorProjection(nn.Module):
    r"""Diagonal projection that anchors marker voxels to their ideal prior.

    In every iterative reconstruction step the operator replaces the voxels
    at the absolute coordinates of the fiducial markers with the known ideal
    image, preventing the optimiser from drifting in those regions.

    .. math::

        \mathcal{P}(\mathbf{x}) =
            (1 - \mathbf{m}) \odot \mathbf{x}
            + \mathbf{m} \odot \mathbf{x}_{\text{prior}}

    Args:
        marker_mask:  Binary spatial mask ``[1, 1, H, W]``  (1 = marker region).
        marker_prior: Ideal marker image ``[1, 1, H, W]``.
    """

    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(
        self,
        marker_mask: torch.Tensor,
        marker_prior: torch.Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer("mask", marker_mask.float())
        self.register_buffer("prior", marker_prior)

    @staticmethod
    def _match_channels(t: torch.Tensor, c: int) -> torch.Tensor:
        """Broadcast a marker mask/prior to ``c`` channels, block-layout aware.

        The VF strategies real-stack complex tensors as ``cat([real, imag])`` —
        a BLOCK layout ``[r0..r_{n-1}, i0..i_{n-1}]``. A single-marker prior is
        ``[m_r, m_i]`` (2ch); anchoring a multi-coil prediction ``[B, 2*ncoil]``
        means tiling each marker channel over its coil block, i.e.
        ``repeat_interleave`` → ``[m_r * ncoil, m_i * ncoil]`` — NOT ``repeat``
        (which would interleave r/i and mis-anchor every coil). Raises when the
        channel counts are incommensurate, rather than silently mis-projecting
        (CLAUDE.md pitfall #9).
        """
        cm = t.shape[1]
        if cm == c:
            return t
        if c % cm == 0:
            return t.repeat_interleave(c // cm, dim=1)
        raise ValueError(
            f"MarkerPriorProjection: cannot broadcast {cm}-channel mask/prior to "
            f"a {c}-channel input ({c} is not a multiple of {cm}). Marker and "
            "prediction channel layouts are incompatible."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply prior projection.

        Args:
            x: Image estimate ``[B, C, H, W]``. When ``C`` exceeds the marker's
                channel count (multi-coil prediction vs single-marker prior) the
                mask/prior are block-broadcast across coils — see
                :meth:`_match_channels`.

        Returns:
            Anchored image ``[B, C, H, W]``."""
        c = x.shape[1]
        mask = self._match_channels(self.mask, c)
        prior = self._match_channels(self.prior, c)
        return (1.0 - mask) * x + mask * prior


__all__ = ["MarkerPriorProjection"]
