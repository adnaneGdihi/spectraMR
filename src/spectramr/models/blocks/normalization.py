"""Normalization Building Blocks
============================

Common normalization layers used across different model architectures.
"""

import torch
from torch import nn

from spectramr.models.initialization import mark_init_protected


def get_adaptive_groups(channels: int, min_channels_per_group: int = 16) -> int:
    """Calculate the number of groups for group normalization."""
    for num_groups in range(min(32, channels), 0, -1):
        if channels % num_groups == 0:
            channels_per_group = channels // num_groups
            if channels_per_group >= min_channels_per_group or num_groups == 1:
                return num_groups
    return 1


class AdaptiveInstanceNorm(nn.Module):
    """Adaptive Instance Normalization for style transfer."""

    def __init__(self, channels: int, style_dim: int):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.style = nn.Linear(style_dim, channels * 2)

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        style_params = self.style(style)
        gamma, beta = style_params.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return torch.as_tensor(self.norm(x) * gamma + beta)


class ConditionalBatchNorm(nn.Module):
    """Conditional Batch Normalization for conditional generation."""

    def __init__(self, channels: int, condition_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(channels, affine=False)
        self.condition = nn.Linear(condition_dim, channels * 2)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        condition_params = self.condition(condition)
        gamma, beta = condition_params.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return torch.as_tensor(self.bn(x) * gamma + beta)


class AdaptiveGroupNorm(nn.Module):
    """Adaptive Group Normalization (AdaGN) for diffusion models."""

    def __init__(self, channels: int, num_groups: int, emb_channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups, channels, affine=False)
        self.proj = nn.Linear(emb_channels, channels * 2)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()
        mark_init_protected(self.proj, "zero FiLM: starts as plain GroupNorm")

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        if emb is None:
            return self.norm(x)
        params = self.proj(emb)
        scale, shift = params.chunk(2, dim=-1)
        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return self.norm(x) * (1.0 + scale) + shift


class ComplexAdaptiveGroupNorm(nn.Module):
    """Complex-valued Adaptive Group Normalization.

    Handles Interleaved [R1, I1, R2, I2, ...] layout.
    Normalizes complex channels by their magnitude variance only.
    IMPORTANT: Does NOT subtract the mean to preserve the DC component in k-space.
    """

    def __init__(self, channels: int, num_groups: int, emb_channels: int):
        super().__init__()
        self.channels = channels  # Total real channels (2*C)
        self.num_groups = num_groups  # Groups for complex channels (C)
        self.eps = 1e-5

        # Scale only: a per-channel shift is a constant over the feature map, which on a
        # k-space block is a delta at the k centre and a cross-hair in the output image.
        C = channels // 2
        self.proj = nn.Linear(emb_channels, C)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()
        mark_init_protected(self.proj, "zero FiLM: starts as plain GroupNorm")

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            emb (torch.Tensor, shape (B, emb_channels), or None): Expected embedding."""
        B, C2, H, W = x.shape
        C = C2 // 2

        # Interleaved [R1, I1, R2, I2, ...] grouped as a [B, G, C/G, 2, H, W] view; strided
        # 0::2 / 1::2 slices would cost a full zero-fill each in backward.
        G = self.num_groups
        xg = x.reshape(B, G, C // G, 2, H, W)

        # Magnitude variance E[|z|^2] about the origin, not the mean: keeps the DC
        # energy (contrast) while stabilising variance.
        var = xg.pow(2).sum(dim=3).mean(dim=(2, 3, 4), keepdim=True)
        inv_std = torch.rsqrt(var + self.eps)
        out = (xg * inv_std.unsqueeze(3)).view(B, C, 2, H, W)

        if emb is not None:
            out = (1.0 + self.proj(emb).view(B, C, 1, 1, 1)) * out
        return out.flatten(1, 2)


__all__ = [
    "AdaptiveGroupNorm",
    "AdaptiveInstanceNorm",
    "ComplexAdaptiveGroupNorm",
    "ConditionalBatchNorm",
    "get_adaptive_groups",
]
