"""Small 3-D convolutional trunks for the slice-to-volume models."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


class ResBlock3d(nn.Module):
    """Pre-activation 3-D residual block, optionally shifted by a conditioning vector."""

    def __init__(self, in_channels: int, out_channels: int, embed_dim: int = 0) -> None:
        super().__init__()
        self.norm1 = _norm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.embed = nn.Linear(embed_dim, out_channels) if embed_dim else None
        self.norm2 = _norm(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor, embedding: Tensor | None = None) -> Tensor:
        h = self.conv1(nn.functional.silu(self.norm1(x)))
        if self.embed is not None and embedding is not None:
            h = h + self.embed(embedding)[:, :, None, None, None]
        h = self.conv2(nn.functional.silu(self.norm2(h)))
        return h + self.skip(x)


def encoder_trunk(in_channels: int, base: int, out_channels: int, levels: int) -> nn.Sequential:
    """``levels`` strided downsamplings; the output grid is the input divided by ``2**levels``."""
    layers: list[nn.Module] = [nn.Conv3d(in_channels, base, 3, padding=1)]
    width = base
    for _ in range(levels):
        layers += [ResBlock3d(width, width), nn.Conv3d(width, width * 2, 3, stride=2, padding=1)]
        width *= 2
    layers += [ResBlock3d(width, width), _norm(width), nn.SiLU()]
    layers.append(nn.Conv3d(width, out_channels, 3, padding=1))
    return nn.Sequential(*layers)


def decoder_trunk(in_channels: int, base: int, out_channels: int, levels: int) -> nn.Sequential:
    """The mirror of :func:`encoder_trunk`."""
    width = base * 2**levels
    layers: list[nn.Module] = [
        nn.Conv3d(in_channels, width, 3, padding=1),
        ResBlock3d(width, width),
    ]
    for _ in range(levels):
        layers += [
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv3d(width, width // 2, 3, padding=1),
            ResBlock3d(width // 2, width // 2),
        ]
        width //= 2
    layers += [_norm(width), nn.SiLU(), nn.Conv3d(width, out_channels, 3, padding=1)]
    return nn.Sequential(*layers)


def pad_to_multiple(volume: Tensor, step: int) -> Tensor:
    """Replicate-pad the far end of each volume axis to a multiple of ``step``."""
    pads = [(-n) % step for n in volume.shape[2:]]
    if not any(pads):
        return volume
    return nn.functional.pad(volume, (0, pads[2], 0, pads[1], 0, pads[0]), mode="replicate")


def time_embedding(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding ``[B, dim]`` of flow times ``t`` in ``[0, 1]``."""
    half = dim // 2
    freqs = torch.exp(-math.log(1e4) * torch.arange(half, device=t.device) / half)
    angles = 1e3 * t[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class VelocityUNet3d(nn.Module):
    """One-level 3-D U-Net predicting the flow velocity on a latent grid."""

    def __init__(
        self, latent_channels: int, cond_channels: int, width: int, embed_dim: int
    ) -> None:
        super().__init__()
        self.stem = nn.Conv3d(latent_channels + cond_channels, width, 3, padding=1)
        self.down_block = ResBlock3d(width, width, embed_dim)
        self.down = nn.Conv3d(width, width * 2, 3, stride=2, padding=1)
        self.middle = nn.ModuleList(ResBlock3d(width * 2, width * 2, embed_dim) for _ in range(2))
        self.up = nn.Conv3d(width * 2, width, 3, padding=1)
        self.up_block = ResBlock3d(width * 2, width, embed_dim)
        self.head = nn.Sequential(
            _norm(width), nn.SiLU(), nn.Conv3d(width, latent_channels, 3, padding=1)
        )

    def forward(self, z: Tensor, cond: Tensor, embedding: Tensor) -> Tensor:
        skip = self.down_block(self.stem(torch.cat([z, cond], dim=1)), embedding)
        h = self.down(skip)
        for block in self.middle:
            h = block(h, embedding)
        h = self.up(nn.functional.interpolate(h, size=skip.shape[2:], mode="nearest"))
        return self.head(self.up_block(torch.cat([h, skip], dim=1), embedding))
