"""The two domain views of an interleaved field, merged on one grid.

A k-space bin and an image pixel at the same ``(row, col)`` index are unrelated
locations, so the stem cannot add a k-space feature map to an image feature map
index by index. :class:`CrossDomainLift` filters the other view where it is local
and transforms the result back with ``fft2c``/``ifft2c`` before the merge, as
``DualDomainAttention`` does with its image branch.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from spectramr.data.normalization.kspace_log import decompress_kspace_log
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.blocks.attention_domains import (
    complex_to_interleaved,
    interleaved_to_complex,
    validate_feature_domain,
)


def both_domain_views(
    x: torch.Tensor, feature_domain: str, log_scaled_channels: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(kspace_view, image_view)`` of an interleaved field.

    Args:
        x: ``[B, 2C, H, W]`` interleaved real/imag, living in ``feature_domain``.
        feature_domain: ``"kspace"`` or ``"image"`` -- which one ``x`` already is.
        log_scaled_channels: Leading real channels of a k-space ``x`` that hold
            ``log1p``-compressed k-space. Their image view is the ``ifft2c`` of the
            decompressed signal; the inverse FFT of a compressed spectrum is not the
            image. Trailing channels (concatenated S-map spectra) stay as given.

    Returns:
        Both views, each ``[B, 2C, H, W]`` interleaved. The one matching
        ``feature_domain`` is ``x`` itself, untransformed.
    """
    h = interleaved_to_complex(x)
    if feature_domain == "kspace":
        n = int(log_scaled_channels) // 2
        if n:
            h = torch.cat([decompress_kspace_log(h[:, :n]), h[:, n:]], dim=1)
        return x, complex_to_interleaved(ifft2c(h))
    return complex_to_interleaved(fft2c(h)), x


def validate_log_scaled_channels(log_scaled_channels: int, in_channels: int) -> int:
    """The compressed-k-space channel count a stem was built with, checked against its input."""
    n = int(log_scaled_channels)
    if n < 0 or n % 2 or n > in_channels:
        raise ValueError(
            f"log_scaled_channels={log_scaled_channels} must be an even count of real "
            f"channels within in_channels={in_channels}."
        )
    return n


class CrossDomainLift(nn.Module):
    """``[B, F + G, H, W]`` -> ``[B, F + F + G, H, W]``, every channel on the input's grid.

    ``F`` field channels are kept as given, then followed by the other view filtered
    by ``conv -> GELU -> conv`` and transformed back onto this grid, then the ``G``
    geometry channels. The geometry planes describe the k-space grid in either domain
    (the bridge appends them after its entry transform), so they are never
    transformed.
    """

    def __init__(
        self,
        in_channels: int,
        feature_domain: str,
        geometry_channels: int = 0,
        log_scaled_channels: int = 0,
    ):
        super().__init__()
        self.geometry_channels = int(geometry_channels)
        field = int(in_channels) - self.geometry_channels
        if field <= 0 or field % 2 or self.geometry_channels % 2 or self.geometry_channels < 0:
            raise ValueError(
                f"CrossDomainLift needs an even, positive count of interleaved field channels "
                f"and an even geometry count; got in_channels={in_channels}, "
                f"geometry_channels={geometry_channels}."
            )
        self.field_channels = field
        self.feature_domain = validate_feature_domain(feature_domain)
        self.log_scaled_channels = validate_log_scaled_channels(log_scaled_channels, field)
        self.other = nn.Sequential(
            nn.Conv2d(field, field, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(field, field, 3, padding=1),
        )
        self.out_channels = 2 * field + self.geometry_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        field, geometry = x[:, : self.field_channels], x[:, self.field_channels :]
        k_view, i_view = both_domain_views(field, self.feature_domain, self.log_scaled_channels)
        # The FFT runs in float32: an fp16 autocast conv output would make a ComplexHalf field.
        if self.feature_domain == "kspace":
            mapped = fft2c(interleaved_to_complex(self.other(i_view).float()))
        else:
            mapped = ifft2c(interleaved_to_complex(self.other(k_view).float()))
        mapped = complex_to_interleaved(mapped).to(field.dtype)
        return torch.cat([field, mapped, geometry], dim=1)
