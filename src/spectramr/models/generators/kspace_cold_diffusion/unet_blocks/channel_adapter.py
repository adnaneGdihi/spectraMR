"""Learned channel projection for the k-space U-Net blocks."""

import torch
from torch import nn


class ChannelAdapter(nn.Module):
    """Learned channel projection for adaptive input/output adaptation.

    Instead of truncating or zero-padding channels (which lose information),
    this module learns a 1x1 convolution to project between different channel counts.
    """

    def __init__(self, in_channels: int, out_channels: int):
        """Initialize channel adapter.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        if in_channels != out_channels:
            # Learned projection using 1x1 convolution
            # bias=False: k-space constant term creates spatial Dirac delta singularity (Hammernik et al. 2018)
            self.adapter = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, padding=0, bias=False
            )
        else:
            # No adaptation needed
            self.adapter = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project channels while preserving gradients.

        Args:
            x: (B, C_in, H, W) input tensor

        Returns:
            (B, C_out, H, W) output tensor
        """
        return self.adapter(x)
