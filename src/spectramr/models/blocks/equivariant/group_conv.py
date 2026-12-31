"""C_n group-equivariant 2D convolution (regular representation).

Implements a cyclic-group (``C_n``) convolution whose feature maps carry
the regular representation of ``C_n``. A feature tensor is laid out as
``[B, C, H, W]`` with ``C = base_channels * group_order``; the trailing
``group_order`` block of channels indexes the group elements.

A single base kernel is shared across all ``group_order`` output
orientations: for output orientation ``r`` it is rotated by ``360 r / n``
degrees in the image plane AND has its *input* group axis cyclically
shifted by ``r``. Together these give ``conv(rho_g x) = rho_g conv(x)``,
where ``rho_g`` rotates every map and shifts the group axis.

Rotations are index permutations of the square rings of the kernel
(:func:`ring_rotation_index`): 90-degree steps equal ``torch.rot90``, so
the layer is exactly equivariant to them. A 45-degree step (``n = 8``)
moves each ring by half a side, a valid ``C_8`` action on the kernel but
only an approximation of the image rotation, which itself needs
interpolation. Finer steps have no such permutation and are refused.

Reference: T. S. Cohen and M. Welling, "Group equivariant convolutional
networks," ICML 2016.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def ring_rotation_index(kernel_size: int, group_order: int) -> torch.Tensor:
    """``[n, k*k]`` source indices rotating a flat ``k x k`` kernel by ``360 r / n`` degrees.

    Ring ``q`` of an odd kernel holds ``8q`` entries, so rotation ``r`` moves it by ``8qr/n``.

    Raises:
        ValueError: If the kernel is even or a ring cannot move by a whole number of entries.
    """
    if kernel_size % 2 == 0 or (kernel_size > 1 and 8 % group_order):
        raise ValueError(
            f"no exact C_{group_order} action on a {kernel_size}x{kernel_size} kernel: "
            "use an odd kernel_size and group_order 4 or 8."
        )
    centre = kernel_size // 2
    index = torch.arange(kernel_size**2).repeat(group_order, 1)
    for q in range(1, centre + 1):
        # Counter-clockwise from the top-right corner, the direction of torch.rot90.
        ring = [(-q, q - i) for i in range(2 * q)] + [(-q + i, -q) for i in range(2 * q)]
        ring += [(-row, -col) for row, col in ring]
        flat = torch.tensor([(centre + r) * kernel_size + centre + c for r, c in ring])
        for r in range(group_order):
            index[r, torch.roll(flat, -(8 * q * r // group_order))] = flat
    return index


class GroupConv2d(nn.Module):
    """Cyclic-group equivariant convolution.

    Args:
        in_channels: Total input channels (must be divisible by
            ``group_order``).
        out_channels: Total output channels (must be divisible by
            ``group_order``).
        kernel_size: Spatial kernel size.
        group_order: Order ``n`` of the cyclic group ``C_n``.
        padding: Spatial padding (defaults to ``kernel_size // 2``).

    Raises:
        ValueError: If channel counts are not divisible by ``group_order``, or the kernel
            has no ``C_n`` action (see :func:`ring_rotation_index`).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        group_order: int = 8,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        n = int(group_order)
        if in_channels % n != 0 or out_channels % n != 0:
            raise ValueError(
                f"GroupConv2d requires channels divisible by group_order={n}; "
                f"got in={in_channels}, out={out_channels}."
            )
        self.group_order = n
        self.in_base = in_channels // n
        self.out_base = out_channels // n
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2 if padding is None else int(padding)

        # Base kernel: [out_base, in_base, n, k, k]; the `n` axis is the
        # input group axis that gets cyclically rolled per output orientation.
        self.weight = nn.Parameter(
            torch.empty(self.out_base, self.in_base, n, self.kernel_size, self.kernel_size)
        )
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        self.bias = nn.Parameter(torch.zeros(self.out_base))
        # Per output orientation: the input group axis rolled, then the kernel rotated.
        rotation = ring_rotation_index(self.kernel_size, n)
        flat = torch.arange(n * self.kernel_size**2).view(n, -1)
        oriented = [torch.roll(flat, shifts=r, dims=0)[:, rotation[r]] for r in range(n)]
        self.register_buffer("_orient", torch.stack(oriented).flatten(), persistent=False)

    def _expanded_weight(self) -> torch.Tensor:
        n = self.group_order
        k = self.kernel_size
        weight = self.weight.flatten(2).index_select(2, self._orient)  # ty: ignore[invalid-argument-type]
        # [out_base, in_base, n_out, n_in, k, k] -> [out_base*n, in_base*n, k, k].
        weight = weight.view(self.out_base, self.in_base, n, n, k, k).transpose(1, 2)
        return weight.reshape(self.out_base * n, self.in_base * n, k, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._expanded_weight()
        bias = self.bias.repeat_interleave(self.group_order)
        return F.conv2d(x, weight, bias, padding=self.padding)
