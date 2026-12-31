import math

import torch
import torch.nn.functional as F
from torch import nn

# The import path is relative to the current file's location.
# The import path is relative to the current file's location.
from spectramr.models.layers.kan.kan_convs.fast_kan_conv import FastKANConv2DLayer
from spectramr.models.layers.kan.kan_convs.wav_kan import WavKANConv2DLayer

_LEAF_OPTIONS = (
    "groups",
    "stride",
    "dilation",
    "grid_size",
    "base_activation",
    "grid_range",
    "dropout",
    "norm_layer",
    "wavelet_type",
    "wav_version",
    "eps",
    "momentum",
    "affine",
    "track_running_stats",
    "num_groups",
)


class DoubleConvWithKAN(nn.Module):
    """(convolution => [GroupNorm] => LeakyReLU) * 2, using KAN layers."""

    def __init__(
        self,
        in_channels,
        out_channels,
        mid_channels=None,
        time_emb_dim=None,
        kan_type="FastKAN",  # "FastKAN" or "WavKAN"
        groups=None,
        stride=None,
        dilation=None,
        grid_size=None,
        base_activation=None,
        grid_range=None,
        dropout=None,
        norm_layer=None,
        wavelet_type=None,
        wav_version=None,
        eps=None,
        momentum=None,
        affine=None,
        track_running_stats=None,
        num_groups=None,
    ):
        """
        Args:
            time_emb_dim: Width of the embedding added after the first convolution; ``None``
                builds no projection.
            groups, stride, dilation, grid_size, base_activation, grid_range, dropout,
                norm_layer, wavelet_type, wav_version, eps, momentum, affine,
                track_running_stats, num_groups: Options of the KAN conv layer and its
                norm; ``None`` leaves the layer's own default.
        """
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels

        local = locals()
        kan_kwargs = {k: local[k] for k in _LEAF_OPTIONS if local[k] is not None}

        if kan_type == "WavKAN":
            KANLayer = WavKANConv2DLayer
        else:
            KANLayer = FastKANConv2DLayer

        # Using GroupNorm as it is generally more stable for GANs/Diffusion than BatchNorm
        self.double_conv = nn.Sequential(
            KANLayer(
                in_channels,
                mid_channels,
                kernel_size=3,
                padding=1,
                **kan_kwargs,
            ),
            nn.GroupNorm(
                math.gcd(32, mid_channels) if mid_channels > 0 else 1,
                mid_channels,
            ),
            nn.LeakyReLU(0.2, inplace=False),
            KANLayer(
                mid_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                **kan_kwargs,
            ),
            nn.GroupNorm(
                math.gcd(32, out_channels) if out_channels > 0 else 1,
                out_channels,
            ),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.time_proj = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, mid_channels))
            if time_emb_dim is not None
            else None
        )

    def forward(self, x, t_emb=None):
        h = self.double_conv[:3](x)
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb)[:, :, None, None]
        return self.double_conv[3:](h)


class DownWithKAN(nn.Module):
    """Downscaling with maxpool then DoubleConvWithKAN."""

    def __init__(
        self,
        in_channels,
        out_channels,
        time_emb_dim=None,
        kan_type="FastKAN",
        groups=None,
        stride=None,
        dilation=None,
        grid_size=None,
        base_activation=None,
        grid_range=None,
        dropout=None,
        norm_layer=None,
        wavelet_type=None,
        wav_version=None,
        eps=None,
        momentum=None,
        affine=None,
        track_running_stats=None,
        num_groups=None,
    ):
        """
        Args:
            kan_type (Any): "FastKAN" or "WavKAN".
            groups, stride, dilation, grid_size, base_activation, grid_range, dropout,
                norm_layer, wavelet_type, wav_version, eps, momentum, affine,
                track_running_stats, num_groups: Options of the KAN conv layer and its
                norm; ``None`` leaves the layer's own default.
        """
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConvWithKAN(
                in_channels,
                out_channels,
                time_emb_dim=time_emb_dim,
                kan_type=kan_type,
            groups=groups,
            stride=stride,
            dilation=dilation,
            grid_size=grid_size,
            base_activation=base_activation,
            grid_range=grid_range,
            dropout=dropout,
            norm_layer=norm_layer,
            wavelet_type=wavelet_type,
            wav_version=wav_version,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
            num_groups=num_groups,
            ),
        )

    def forward(self, x, t_emb=None):
        pool, conv = self.maxpool_conv
        return conv(pool(x), t_emb)


class UpWithKAN(nn.Module):
    """Upscaling with ConvTranspose2d then DoubleConvWithKAN."""

    def __init__(
        self,
        in_channels,
        out_channels,
        bilinear=False,
        time_emb_dim=None,
        kan_type="FastKAN",
        groups=None,
        stride=None,
        dilation=None,
        grid_size=None,
        base_activation=None,
        grid_range=None,
        dropout=None,
        norm_layer=None,
        wavelet_type=None,
        wav_version=None,
        eps=None,
        momentum=None,
        affine=None,
        track_running_stats=None,
        num_groups=None,
    ):
        """
        Args:
            kan_type (Any): "FastKAN" or "WavKAN".
            groups, stride, dilation, grid_size, base_activation, grid_range, dropout,
                norm_layer, wavelet_type, wav_version, eps, momentum, affine,
                track_running_stats, num_groups: Options of the KAN conv layer and its
                norm; ``None`` leaves the layer's own default.
        """
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels,
            in_channels // 2,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConvWithKAN(
            in_channels,
            out_channels,
            time_emb_dim=time_emb_dim,
            kan_type=kan_type,
            groups=groups,
            stride=stride,
            dilation=dilation,
            grid_size=grid_size,
            base_activation=base_activation,
            grid_range=grid_range,
            dropout=dropout,
            norm_layer=norm_layer,
            wavelet_type=wavelet_type,
            wav_version=wav_version,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
            num_groups=num_groups,
        )

    def forward(self, x1, x2, t_emb=None):
        x1 = self.up(x1)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x, t_emb)
