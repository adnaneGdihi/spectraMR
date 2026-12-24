"""The k-space U-Net residual block."""

import torch
from torch import nn

from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.activations import (
    _resolve_activation,
)
from spectramr.models.layers.complex_conv import ComplexConv2d


class KSpaceUNetBlock(nn.Module):
    """Basic U-Net block for k-space processing with phase preservation via residual connections."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        padding_mode: str = "circular",
        use_batch_norm: bool = True,
        activation: str = "leaky_relu",
        use_complex_conv: bool = False,
        residual_weight: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.residual_weight = residual_weight
        self.use_residual = residual_weight > 0 and in_channels == out_channels

        if use_complex_conv:
            # Complex convolution expects 2x channels (real+imag) or separate inputs
            # Here we assume concatenated inputs [B, 2*C, H, W]
            # Output is also [B, 2*C, H, W]
            self.conv1 = ComplexConv2d(
                in_channels // 2,
                out_channels // 2,
                kernel_size,
                stride,
                padding,
                padding_mode=padding_mode,
                bias=False,
            )
            self.conv2 = ComplexConv2d(
                out_channels // 2,
                out_channels // 2,
                kernel_size,
                stride,
                padding,
                padding_mode=padding_mode,
                bias=False,
            )
        else:
            self.conv1 = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                padding_mode=padding_mode,
                bias=not use_batch_norm,
            )
            self.conv2 = nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                padding_mode=padding_mode,
                bias=not use_batch_norm,
            )

        # [STABILIZATION] Disabled k-space normalization to preserve spectrum distribution
        # Standard BN/GN destroys 1/f energy distribution, flattening contrast and removing details.
        self.bn1 = self.bn2 = nn.Identity()

        self.activation = _resolve_activation(activation, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Store input for residual connection (preserves original phase reference)
        residual = x if self.use_residual else None

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.activation(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.activation(x)

        # Add scaled residual connection to preserve phase information
        # Phase = atan2(imag, real), residual preserves original phase reference
        if residual is not None:
            x = x + self.residual_weight * residual

        return x
