"""Input adaptation of an RGB patch embedding."""

from __future__ import annotations

import torch
from torch import nn


def single_channel_projection(rgb: nn.Conv2d) -> nn.Conv2d:
    """``rgb`` for a gray image: its filters summed over the input channels.

    The sum gives the tokens of the gray image repeated over RGB; the mean gives a third.
    """
    gray = nn.Conv2d(
        1,
        rgb.out_channels,
        kernel_size=rgb.kernel_size,  # ty: ignore[invalid-argument-type]
        stride=rgb.stride,  # ty: ignore[invalid-argument-type]
        padding=rgb.padding,  # ty: ignore[invalid-argument-type]
        bias=rgb.bias is not None,
    )
    with torch.no_grad():
        gray.weight.copy_(rgb.weight.sum(dim=1, keepdim=True))
        if rgb.bias is not None and gray.bias is not None:
            gray.bias.copy_(rgb.bias)
    return gray
