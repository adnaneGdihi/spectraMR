"""Disentangled Encoders for UMR Pillar I.

This module implements the encoders responsible for separating anatomical structure
from physics/contrast information using contrastive learning.
"""

import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from spectramr.models.registry import register_model


class AnatomyEncoder(nn.Module):
    """3D CNN Encoder for Anatomical Features (Structure)."""

    def __init__(
        self,
        in_channels: int = 1,
        out_dim: int = 256,
        base_filters: int = 32,
    ):
        super().__init__()
        self.out_dim = out_dim

        # Simple 3D ResNet-like encoder structure
        self.conv_in = nn.Conv3d(in_channels, base_filters, kernel_size=3, padding=1)
        self.bn_in = nn.BatchNorm3d(base_filters)
        self.act = nn.LeakyReLU(0.2, inplace=True)

        self.blocks = nn.Sequential(
            self._make_layer(base_filters, base_filters * 2),  # -> /2
            self._make_layer(base_filters * 2, base_filters * 4),  # -> /4
            self._make_layer(base_filters * 4, base_filters * 8),  # -> /8
        )

        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(base_filters * 8, out_dim)

    def _make_layer(self, in_c: int, out_c: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(out_c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: Float[Tensor, "B C D H W"]) -> Float[Tensor, "B OutDim"]:
        x = self.act(self.bn_in(self.conv_in(x)))
        x = self.blocks(x)
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


class PhysicsEncoder(nn.Module):
    """3D CNN Encoder for Physics Features (Contrast).

    Typically shallower or smaller than AnatomyEncoder as contrast
    is a global style property.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_dim: int = 64,
        base_filters: int = 16,
    ):
        super().__init__()
        self.out_dim = out_dim

        self.features = nn.Sequential(
            nn.Conv3d(in_channels, base_filters, kernel_size=3, stride=2, padding=1),  # /2
            nn.InstanceNorm3d(base_filters),
            nn.LeakyReLU(0.2),
            nn.Conv3d(base_filters, base_filters * 2, kernel_size=3, stride=2, padding=1),  # /4
            nn.InstanceNorm3d(base_filters * 2),
            nn.LeakyReLU(0.2),
            nn.Conv3d(base_filters * 2, base_filters * 4, kernel_size=3, stride=2, padding=1),  # /8
            nn.InstanceNorm3d(base_filters * 4),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )

        self.fc = nn.Linear(base_filters * 4, out_dim)

    def forward(self, x: Float[Tensor, "B C D H W"]) -> Float[Tensor, "B OutDim"]:
        x = self.features(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


@register_model(name="disentangled_encoder", training_mode="encoder")
class DisentangledEncoder(nn.Module):
    """Wrapper combining Anatomy and Physics encoders."""

    def __init__(
        self,
        anatomy_dim: int = 256,
        physics_dim: int = 64,
        in_channels: int = 1,
    ):
        super().__init__()
        self.encoder_geo = AnatomyEncoder(in_channels, anatomy_dim)
        self.encoder_phy = PhysicsEncoder(in_channels, physics_dim)

    def forward(
        self, x: Float[Tensor, "B C D H W"]
    ) -> tuple[Float[Tensor, "B D_geo"], Float[Tensor, "B D_phy"]]:
        """Encode input into disentangled representations.

        Args:
            x: Input 3D volume.

        Returns:
            Tuple of (z_geo, z_phy)."""
        z_geo = self.encoder_geo(x)
        z_phy = self.encoder_phy(x)
        return z_geo, z_phy
