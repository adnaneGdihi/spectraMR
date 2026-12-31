"""Coil-gauge layer: equivariant to any unitary remix of the coil axis.

Features are coil-vector fields ``V`` in ``C^{B x A x C x H x W}``. The only
operations that touch the coil index are a data-derived ``C x C`` matrix that
transforms as ``U R U^H`` and invariants of ``V``, so ``f(U V) = U f(V)``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from spectramr.models.layers.complex_conv import ComplexConv2d

_EPS = 1e-12


def require_int(name: str, value: object, minimum: int) -> None:
    """Raise unless ``value`` is an int (not a bool) of at least ``minimum``."""
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


class CoilGaugeLayer(nn.Module):
    """Shared complex convolution, invariant gate and equivariant coil mixing.

    Args:
        in_fields: Coil-vector fields of the input.
        out_fields: Coil-vector fields of the output.
        kernel_size: Odd side of the spatial convolution, shared by every coil.
        mixing_degree: Degree of the polynomial in the coil matrix that mixes coils.
        mixing_window: Odd side of the window the coil matrix is averaged over;
            0 averages over the whole image (one matrix per sample).
        residual: Add the input when ``in_fields == out_fields``.
    """

    def __init__(
        self,
        in_fields: int,
        out_fields: int,
        kernel_size: int = 3,
        mixing_degree: int = 2,
        mixing_window: int = 5,
        residual: bool = True,
    ) -> None:
        super().__init__()
        require_int("in_fields", in_fields, 1)
        require_int("out_fields", out_fields, 1)
        require_int("kernel_size", kernel_size, 1)
        require_int("mixing_degree", mixing_degree, 0)
        require_int("mixing_window", mixing_window, 0)
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if mixing_window and mixing_window % 2 == 0:
            raise ValueError(f"mixing_window must be 0 or odd, got {mixing_window}")
        if not isinstance(residual, bool):
            raise ValueError(f"residual must be a bool, got {residual!r}")
        self.mixing_window = mixing_window
        self.residual = residual and in_fields == out_fields
        # No bias: a constant added per coil would not rotate with the coils.
        self.conv = ComplexConv2d(
            in_fields, out_fields, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.gate = nn.Conv2d(2 * out_fields**2, out_fields, 3, padding=1)
        weights = torch.zeros(mixing_degree + 1)
        weights[0] = 1.0
        self.mixing_weights = nn.Parameter(weights)

    def _coil_matrix(self, x: Tensor) -> Tensor:
        """Trace-normalised ``sum_a X_a X_a^H``, ``[B, C, C, H|1, W|1]``."""
        r = torch.einsum("bachw,baehw->bcehw", x, x.conj())
        if self.mixing_window == 0:
            r = r.mean(dim=(-2, -1), keepdim=True)
        elif self.mixing_window > 1:
            b, c, _, h, w = r.shape
            planes = torch.view_as_real(r).permute(0, 5, 1, 2, 3, 4).reshape(b, 2 * c * c, h, w)
            planes = F.avg_pool2d(
                planes,
                self.mixing_window,
                stride=1,
                padding=self.mixing_window // 2,
                count_include_pad=False,
            )
            planes = planes.reshape(b, 2, c, c, h, w).permute(0, 2, 3, 4, 5, 1)
            r = torch.view_as_complex(planes.contiguous())
        trace = r.diagonal(dim1=1, dim2=2).real.sum(-1)
        return r / trace.clamp_min(_EPS)[:, None, None]

    def forward(self, v: Tensor) -> Tensor:
        """Map complex ``[B, A, C, H, W]`` fields to ``[B, A', C, H, W]``."""
        b, a, c, h, w = v.shape
        flat = v.transpose(1, 2).reshape(b * c, a, h, w)
        real, imag = self.conv(flat.real, flat.imag)
        x = torch.complex(real, imag).reshape(b, c, -1, h, w).transpose(1, 2)

        gram = torch.einsum("bachw,bdchw->badhw", x.conj(), x)
        trace = gram.diagonal(dim1=1, dim2=2).real.sum(-1).mean(dim=(-2, -1))
        gram = gram / trace.clamp_min(_EPS)[:, None, None, None, None]
        invariants = torch.cat([gram.real, gram.imag], dim=1).flatten(1, 2)
        x = x * torch.sigmoid(self.gate(invariants)).unsqueeze(2)

        if self.mixing_weights.numel() > 1:
            r = self._coil_matrix(x)
            power = x
            x = self.mixing_weights[0] * power
            for weight in self.mixing_weights[1:]:
                power = torch.einsum("bcehw,baehw->bachw", r, power)
                x = x + weight * power
        else:
            x = self.mixing_weights[0] * x
        return v + x if self.residual else x


__all__ = ["CoilGaugeLayer", "require_int"]
