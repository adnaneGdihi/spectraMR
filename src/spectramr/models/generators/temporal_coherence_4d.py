"""Temporal Coherence 4D Generator for dynamic MRI reconstruction.

2D convolutions over a stack of frames laid out as channels. The first convolution
mixes the frames into features, and the attention is over those feature channels:
no layer after it has a frame axis or a frame order.

Reference:
    Qin et al., "Convolutional Recurrent Neural Networks for Dynamic
    MR Image Reconstruction", IEEE TMI, 2019.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

from spectramr.models.blocks.grad_checkpointing import GradCheckpointingMixin
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model


class _TemporalAttention(nn.Module):
    """Self-attention across the feature channels that hold the mixed frames."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.scale = ch**-0.5
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, C, H * W).permute(1, 0, 2, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, C, HW]
        # Contract over HW: a [HW, HW] spatial attention map is 64 GiB on a 256² grid.
        attn = (q @ k.transpose(-1, -2)) * self.scale  # [B, C, C]
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).reshape(B, C, H, W)  # [B, C, HW] -> [B, C, H, W]
        return x + self.proj(out)


@register_model(name="temporal_coherence_4d", training_mode="reconstruction")
class TemporalCoherence4DGenerator(GradCheckpointingMixin, IGenerator, nn.Module):
    """Frame-stacked generator for dynamic MRI reconstruction.

    The input is ``in_channels * frame_stack`` channels of stacked frames, or a single
    frame of ``in_channels``, which is repeated ``frame_stack`` times.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        feature_dim: int = 64,
        num_3d_layers: int = 4,
        frame_stack: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Frame encoder (2D)
        self.intro = nn.Conv2d(in_channels * frame_stack, feature_dim, 3, padding=1)

        # Spatial-temporal backbone
        layers: list[nn.Module] = []
        for i in range(num_3d_layers):
            layers.extend(
                [
                    nn.Conv2d(feature_dim, feature_dim, 3, padding=1),
                    nn.GroupNorm(min(32, feature_dim), feature_dim),
                    nn.SiLU(),
                ]
            )
            if i % 2 == 1:
                layers.append(_TemporalAttention(feature_dim))
        self.backbone = nn.Sequential(*layers)
        self._ckpt_segments = max(1, num_3d_layers)

        self.out_conv = nn.Conv2d(feature_dim, out_channels, 3, padding=1)
        self.frame_stack = frame_stack

    @property
    def name(self) -> str:
        return "temporal_coherence_4d"

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        stacked = self.in_channels * self.frame_stack
        if x.shape[1] not in (self.in_channels, stacked):
            raise ValueError(
                f"temporal_coherence_4d takes one frame ({self.in_channels} channels) or "
                f"{self.frame_stack} stacked frames ({stacked} channels); got {x.shape[1]}."
            )
        if x.shape[1] != stacked:
            x = x.repeat(1, self.frame_stack, 1, 1)
        h = self.intro(x)
        if self._checkpointing_active():
            h = checkpoint_sequential(self.backbone, self._ckpt_segments, h, use_reentrant=False)
        else:
            h = self.backbone(h)
        return self.out_conv(h)

    def generate(self, z: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward(z, **kwargs)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], self.out_channels, *input_shape[2:])

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
