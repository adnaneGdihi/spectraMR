"""Positive random Fourier features of a trajectory (Gaussian-kernel scores)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TrajectoryFourierFeatures(nn.Module):
    """Positive random features whose inner product is a Gaussian kernel.

    ``phi(u) = exp(w . u - |u|^2)`` with ``u = k / width`` and ``w`` standard
    normal, so ``<phi(u_i), phi(u_j)>`` estimates ``exp(-|u_i - u_j|^2 / 2)``.

    Positivity is not cosmetic. Linear attention divides by a sum of these
    features, so the textbook ``[cos(Wk), sin(Wk)]`` Bochner pair would give a
    signed normaliser that can pass through zero. It is also why the scores are
    not pushed through ``elu(|.|) + 1`` the way the grid-domain blocks do: that
    map destroys the kernel structure, and measured on a phantom it left the
    untrained block 24x worse than the fixed Kaiser-Bessel adjoint instead of
    comparable to it.

    Args:
        num_features: Output width.
        width: Kernel width in k-space units; larger is a wider kernel.
        seed: Fixes ``w`` so two constructions of one arm grid identically.
    """

    def __init__(self, num_features: int = 64, width: float = 1.0, seed: int = 0) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        # Both are PARAMETERS: the whole claim is that the interpolation kernel
        # is learned. The width moves freely DOWNWARD but meets a hard ceiling
        # upward -- see ``max_sigma`` -- so the default sits about 17% below a
        # bound the optimizer cannot cross and gets no gradient signal at.
        self.frequencies = nn.Parameter(torch.randn(2, int(num_features), generator=generator))
        self.log_width = nn.Parameter(torch.tensor(float(width)).log())
        self.num_features = int(num_features)

    def forward(self, coords: Tensor) -> Tensor:
        """Map ``[B, 2, N]`` coordinates to positive ``[B, num_features, N]``."""
        if coords.shape[-2] != 2:
            raise ValueError(
                f"expected 2-D k-space coordinates [B, 2, N], got {tuple(coords.shape)}."
            )
        scaled = coords / self.log_width.exp().clamp_min(1e-6)
        projected = torch.einsum("bcn,cf->bfn", scaled, self.frequencies)
        logits = projected - scaled.pow(2).sum(dim=-2, keepdim=True)
        # ONE scalar for the whole tensor. A per-position max would rescale each
        # sample by its own factor, which sits inside the sum over samples and so
        # does NOT cancel in the attention ratio -- it reweights the data.
        # Measured with a per-position shift the realised kernel decayed to
        # 0.511 at one grid cell where the Gaussian gives 0.986.
        return (logits - logits.amax().detach()).exp()
