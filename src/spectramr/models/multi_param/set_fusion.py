"""Any number of contrasts to a fixed number of channels: one encoder per contrast, shared, then
the mean and the maximum over the contrasts that were acquired."""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["SetFusion"]


class SetFusion(nn.Module):
    """``[B, N_c, H, W]`` images and their codes to ``[B, 2 width, H, W]``; invariant to the order
    of the contrasts, and ``N_c`` may differ from call to call."""

    def __init__(self, code_width: int = 0, width: int = 16) -> None:
        super().__init__()
        self.out_channels = 2 * width
        self.encoder = nn.Sequential(
            nn.Conv2d(1 + code_width, width, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(),
        )

    def forward(
        self, x: torch.Tensor, codes: torch.Tensor | None, present: torch.Tensor | None
    ) -> torch.Tensor:
        """``codes`` ``[B, N_c, k, H, W]``; ``present`` ``[B, N_c]`` 1 for an acquired contrast."""
        b, n = x.shape[:2]
        inputs = x[:, :, None] if codes is None else torch.cat([x[:, :, None], codes], dim=2)
        features = self.encoder(inputs.flatten(0, 1)).unflatten(0, (b, n))
        keep = x.new_ones(b, n) if present is None else present
        keep = keep[:, :, None, None, None]
        mean = (features * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        # The encoder ends in a ReLU, so 0 is the neutral element of the maximum.
        return torch.cat([mean, (features * keep).amax(1)], dim=1)
