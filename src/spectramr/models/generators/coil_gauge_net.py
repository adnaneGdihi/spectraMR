"""Coil-gauge network: ``f(U y) = U f(y)`` for every unitary ``U`` on the coil axis.

K-space in, k-space out. The body works on coil images and couples coils only
through ``CoilGaugeLayer``, so one set of weights serves any coil count and any
unitary coil basis (rotation, permutation, per-coil phase).
"""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import Tensor, nn

from spectramr.core.metrics.coil_manifold import as_complex_coils, as_interleaved
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.blocks.coil_gauge_layers import CoilGaugeLayer, require_int
from spectramr.models.generators.e2e_varnet_backbone import physics_precision
from spectramr.models.registry import register_model


@register_model(
    name="coil_gauge_net",
    training_mode="reconstruction",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="kspace",
    accepts_complex=True,
    expects_real_imag_interleaved=True,
)
class CoilGaugeNet(nn.Module):
    """Unitary-coil-equivariant reconstruction network.

    Args:
        in_channels: Real channels of the input (``2 * coils``, interleaved). It
            sizes no parameter; the forward accepts any even channel count.
        out_channels: Must equal ``in_channels``.
        fields: Coil-vector fields carried between layers.
        depth: Number of layers; the last one emits a single field.
        kernel_size: Odd side of the spatial convolution.
        mixing_degree: Degree of the coil-mixing polynomial.
        mixing_window: Odd averaging window of the coil matrix, or 0 for global.
        residual: Residual connection in layers that keep the field count.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        fields: int = 8,
        depth: int = 4,
        kernel_size: int = 3,
        mixing_degree: int = 2,
        mixing_window: int = 5,
        residual: bool = True,
    ) -> None:
        super().__init__()
        require_int("in_channels", in_channels, 2)
        require_int("fields", fields, 1)
        require_int("depth", depth, 1)
        if in_channels != out_channels or in_channels % 2:
            raise ValueError(
                "coil_gauge_net maps interleaved coil k-space in place: in_channels must "
                f"be even and equal out_channels, got {in_channels}, {out_channels}"
            )
        widths = [1, *([fields] * (depth - 1)), 1]
        self.layers = nn.Sequential(
            *(
                CoilGaugeLayer(a, b, kernel_size, mixing_degree, mixing_window, residual)
                for a, b in pairwise(widths)
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        """Map coil k-space ``[B, 2C, H, W]`` (or complex ``[B, C, H, W]``) to the same layout."""
        # No `timesteps` or **kwargs: strategies pass zeros to any forward that accepts them.
        # Complex tensors have no half type, so the body runs at single precision or above.
        with physics_precision(x.device):
            if not torch.is_complex(x) and x.dtype != torch.float64:
                x = x.float()
            images = ifft2c(as_complex_coils(x, name="input"))
            h, w = images.shape[-2:]
            # Summed over coils, so an all-zero coil changes nothing.
            energy = (images.real.square() + images.imag.square()).sum(dim=(1, 2, 3))
            scale = (energy / (h * w)).clamp_min(1e-24).sqrt()[:, None, None, None]
            fields = self.layers((images / scale).unsqueeze(1))
            out = fft2c(scale * fields.squeeze(1))
            return out if torch.is_complex(x) else as_interleaved(out)
