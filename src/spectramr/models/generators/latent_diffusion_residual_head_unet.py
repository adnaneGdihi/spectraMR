"""Pixel-space residual head of the latent-diffusion-with-residual-head generator."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class _ResidualHeadUNet(nn.Module):
    """Small UNet operating in pixel space on the decoded image.

    Three configurable hyperparameters: ``base_channels``, ``depth``
    (number of down/up blocks), and ``contrast_dim`` (size of the
    contrast embedding consumed via FiLM-style conditioning).

    Intentionally small -- the spec calls for a "lightweight" head; we
    sanity-check the parameter ratio in
    :meth:`LatentDiffusionWithResidualHead.residual_head_param_ratio`.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 3,
        contrast_dim: int = 0,
    ) -> None:
        super().__init__()
        self.contrast_dim = contrast_dim

        # Encoder path
        encoders: list[nn.Module] = []
        ch = in_channels
        chs: list[int] = []
        for d in range(depth):
            out_ch = base_channels * (2**d)
            encoders.append(
                nn.Sequential(
                    nn.Conv2d(ch, out_ch, kernel_size=3, padding=1),
                    nn.GroupNorm(min(8, out_ch), out_ch),
                    nn.SiLU(),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.GroupNorm(min(8, out_ch), out_ch),
                    nn.SiLU(),
                )
            )
            chs.append(out_ch)
            ch = out_ch
        self.encoders = nn.ModuleList(encoders)

        # Bottleneck FiLM modulation for contrast conditioning
        if contrast_dim > 0:
            self.film = nn.Linear(contrast_dim, ch * 2)
        else:
            self.film = None

        # Decoder path (mirror of encoder)
        decoders: list[nn.Module] = []
        for d in reversed(range(depth)):
            in_ch = chs[d] * 2 if d < depth - 1 else chs[d]
            out_ch = chs[d - 1] if d > 0 else base_channels
            decoders.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.GroupNorm(min(8, out_ch), out_ch),
                    nn.SiLU(),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.GroupNorm(min(8, out_ch), out_ch),
                    nn.SiLU(),
                )
            )
        self.decoders = nn.ModuleList(decoders)
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

        # Zero-init the final conv so the head starts as a no-op
        # (identity residual). The backbone's decoded image is preserved
        # at t=0 and the head only gradually contributes high-frequency
        # detail as it trains -- avoids destabilising the backbone.
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward(
        self, x: torch.Tensor, contrast_embedding: torch.Tensor | None = None
    ) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        h = x
        for i, enc in enumerate(self.encoders):
            h = enc(h)
            skips.append(h)
            if i < len(self.encoders) - 1:
                h = F.avg_pool2d(h, 2)

        if self.film is not None and contrast_embedding is not None:
            gamma_beta = self.film(contrast_embedding)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
            h = h * (1.0 + gamma) + beta

        for i, dec in enumerate(self.decoders):
            if i > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
                skip = skips[len(skips) - 1 - i]
                # Crop / pad to skip's spatial shape (handles odd dims).
                if h.shape[-2:] != skip.shape[-2:]:
                    h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
                h = torch.cat([h, skip], dim=1)
            h = dec(h)

        return self.out_conv(h)
