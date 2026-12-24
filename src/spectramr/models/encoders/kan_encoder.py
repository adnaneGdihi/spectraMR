"""KAN Encoder Implementation
==========================

This module provides a KAN (Kolmogorov-Arnold Network) based encoder
implementation using FastKANConvLayer.
"""

import torch
import torch.nn as nn

from spectramr.models.layers.kan.fastkanconv import FastKANConvLayer
from spectramr.models.registry import register_model


class KANBlock(nn.Module):
    """Basic KAN Block with convolution, normalization and activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        kan_type: str = "BSpline",
        norm_layer: nn.Module | None = nn.InstanceNorm2d,
    ):
        super().__init__()
        self.conv = FastKANConvLayer(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            kan_type=kan_type,
        )
        self.norm = norm_layer(out_channels) if norm_layer else nn.Identity()
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


@register_model(name="kan_encoder", training_mode="encoder")
class KANEncoder(nn.Module):
    """Encoder using KAN convolutions."""

    def __init__(
        self,
        in_channels: int = 1,
        features: list[int] = [32, 64, 128, 256],
        kan_type: str = "BSpline",
        norm_layer: nn.Module | None = nn.InstanceNorm2d,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.features = features
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        current_channels = in_channels
        for feature in features:
            # Double KAN block
            block = nn.Sequential(
                KANBlock(
                    current_channels,
                    feature,
                    kan_type=kan_type,
                    norm_layer=norm_layer,
                ),
                KANBlock(
                    feature,
                    feature,
                    kan_type=kan_type,
                    norm_layer=norm_layer,
                ),
            )
            self.layers.append(block)

            # Downsample
            self.downsamples.append(nn.AvgPool2d(2))
            current_channels = feature

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            features.append(x)
            x = self.downsamples[i](x)
            x = self.dropout(x)

        return features
