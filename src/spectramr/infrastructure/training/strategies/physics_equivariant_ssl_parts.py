"""Operator pool constants and the linear latent operator of the physics-equivariant SSL strategy.

Split out of ``physics_equivariant_ssl_strategy``; ``_apply_operator`` stays there with
the k-space transforms.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# Operators that ``_apply_operator`` can dispatch on. Any ``operator_pool``
# entry outside this set is rejected at construction (pitfall #9).
_SUPPORTED_OPERATORS = frozenset({"fft_shift", "kspace_phase_shift", "rigid_rotation_small"})

# Latent-operator families ``__init__`` knows how to build. Only the linear
# family is implemented; an unknown value must raise, not degrade.
_SUPPORTED_LATENT_OPERATOR_TYPES = frozenset({"linear"})


class _LinearLatentOperator(nn.Module):
    """Per-operator learnable matrix g_φ^{(k)} ∈ R^{d x d}."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.matrix = nn.Parameter(torch.eye(latent_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.matrix.T


def _make_operator_pool(device: torch.device) -> list[str]:
    """Return the default operator pool.

    Each entry is a *string identifier* that ``_apply_operator`` knows
    how to dispatch on. The two k-space operators are implemented via the
    physics SSOT (``spectramr.infrastructure.physics.fft_ops``); the rigid
    rotation is an image-domain affine. Only operators that are actually
    implemented are advertised here — no silent unimplemented entries.
    """
    return ["fft_shift", "kspace_phase_shift", "rigid_rotation_small"]


def _rotation_theta(angles: torch.Tensor) -> torch.Tensor:
    """``[b, 2, 3]`` affine matrices of in-plane rotations by ``angles`` (radians), no shift."""
    theta = torch.zeros(angles.shape[0], 2, 3, device=angles.device)
    theta[:, 0, 0] = torch.cos(angles)
    theta[:, 0, 1] = -torch.sin(angles)
    theta[:, 1, 0] = torch.sin(angles)
    theta[:, 1, 1] = torch.cos(angles)
    return theta
