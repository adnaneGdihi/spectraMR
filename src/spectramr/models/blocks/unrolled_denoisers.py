"""The regularisers of the two published unrolled baselines.

``FastMRIUnet`` and ``NormUnet`` follow the fastMRI reference U-Net used by E2E-VarNet
(Sriram et al., MICCAI 2020): instance norm, LeakyReLU 0.2, average-pool down, transpose-conv
up, and per-sample mean/std normalisation around it. ``ModlResidualCNN`` is MoDL's shared
denoiser (Aggarwal et al., TMI 2019): conv + batch norm + ReLU layers around a residual.
All three read and write one complex image as two real channels.
"""

from __future__ import annotations

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["FastMRIUnet", "ModlResidualCNN", "NormUnet"]


def _conv_block(in_chans: int, out_chans: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for c_in in (in_chans, out_chans):
        layers += [
            nn.Conv2d(c_in, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        ]
    return nn.Sequential(*layers)


def _up_block(in_chans: int, out_chans: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2, bias=False),
        nn.InstanceNorm2d(out_chans),
        nn.LeakyReLU(negative_slope=0.2, inplace=True),
    )


class FastMRIUnet(nn.Module):
    """The fastMRI U-Net; spatial sides must be multiples of ``2**pools`` (``NormUnet`` pads)."""

    def __init__(self, *, in_chans: int, out_chans: int, chans: int, pools: int) -> None:
        super().__init__()
        self.down = nn.ModuleList([_conv_block(in_chans, chans)])
        ch = chans
        for _ in range(pools - 1):
            self.down.append(_conv_block(ch, ch * 2))
            ch *= 2
        self.bottom = _conv_block(ch, ch * 2)
        self.up_conv = nn.ModuleList()
        self.up = nn.ModuleList()
        for _ in range(pools - 1):
            self.up_conv.append(_up_block(ch * 2, ch))
            self.up.append(_conv_block(ch * 2, ch))
            ch //= 2
        self.up_conv.append(_up_block(ch * 2, ch))
        self.up.append(
            nn.Sequential(_conv_block(ch * 2, ch), nn.Conv2d(ch, out_chans, kernel_size=1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        x = self.bottom(x)
        for up_conv, block in zip(self.up_conv, self.up, strict=True):
            x = block(torch.cat([up_conv(x), skips.pop()], dim=1))
        return x


class NormUnet(nn.Module):
    """``FastMRIUnet`` on one complex image ``[N, 2, H, W]``, normalised per sample and padded."""

    def __init__(self, *, chans: int, pools: int) -> None:
        super().__init__()
        self.multiple = 2**pools
        self.unet = FastMRIUnet(in_chans=2, out_chans=2, chans=chans, pools=pools)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        flat = x.reshape(n, c, h * w)
        mean = flat.mean(dim=2).view(n, c, 1, 1)
        # Exact-zero guard on the variance (not a floor): any scale stays exact, and an
        # all-zero sample gets finite values and gradients.
        var = flat.var(dim=2).view(n, c, 1, 1)
        std = torch.where(var > 0, var, torch.ones_like(var)).sqrt()
        x = (x - mean) / std
        pad_h, pad_w = -h % self.multiple, -w % self.multiple
        x = F.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
        x = self.unet(x)
        x = x[..., pad_h // 2 : pad_h // 2 + h, pad_w // 2 : pad_w // 2 + w]
        return x * std + mean


class ModlResidualCNN(nn.Module):
    """``x + net(x)``: conv(2->F)+BN+ReLU, (layers-2) x conv(F->F)+BN+ReLU, conv(F->2)+BN.

    Two declared deviations from the reference code: the last BatchNorm's gain starts at
    zero, so the denoiser is the identity at initialisation whatever the input scale; and
    ``momentum`` is the caller's, so a denoiser shared by K unrolls can take 0.1 / K.
    """

    def __init__(self, *, features: int, layers: int, momentum: float) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError(f"ModlResidualCNN needs layers >= 2, got {layers}.")
        if not 0.0 < momentum <= 1.0:
            raise ValueError(f"ModlResidualCNN needs 0 < momentum <= 1, got {momentum!r}.")
        self.features = int(features)
        self.layers = int(layers)
        self.momentum = float(momentum)
        widths = [2] + [features] * (layers - 1) + [2]
        body: list[nn.Module] = []
        for i, (c_in, c_out) in enumerate(pairwise(widths)):
            body += [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out, momentum=self.momentum),
            ]
            if i < layers - 1:
                body.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*body)
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)
