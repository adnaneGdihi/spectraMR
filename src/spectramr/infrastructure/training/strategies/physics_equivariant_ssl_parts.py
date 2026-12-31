"""Operator pool constants and the linear latent operator of the physics-equivariant SSL strategy.

Split out of ``physics_equivariant_ssl_strategy``; ``_apply_operator`` stays there with
the k-space transforms.
"""

from __future__ import annotations

from typing import Any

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


def _read_knobs(
    pe: dict[str, Any], device: torch.device
) -> tuple[int, float, float, str, list[str]]:
    """``(latent_dim, lambda_var, gamma_var, latent_operator_type, operator_pool)`` of the block."""
    # extra="forbid"-equivalent typo rejection, strategy-side: an unknown
    # key (e.g. a typo'd "latent_dimm") would otherwise be silently dropped
    # by ``pe.get(..., default)`` — an unread knob (pitfall #15). Validate
    # the supplied keys against the advertised set and raise on any extra.
    # (A typed training.physics_eq_ssl schema block is the fuller fix but
    # would require mounting on TrainingStrategyConfigSchema; this guard
    # gives the same protection without the schema edit.)
    _known = {
        "latent_dim",
        "lambda_var",
        "gamma_var",
        "latent_operator_type",
        "operator_pool",
    }
    unknown = set(pe) - _known
    if unknown:
        raise ValueError(
            f"Unknown physics_eq_ssl knob(s) {sorted(unknown)}; supported: {sorted(_known)}."
        )
    latent_dim = int(pe.get("latent_dim", 128))
    lambda_var = float(pe.get("lambda_var", 0.1))
    gamma_var = float(pe.get("gamma_var", 1.0))
    # ``latent_operator_type`` is an advertised knob: validate it against
    # the implemented set and raise on an unknown value rather than
    # silently ignoring the config (pitfall #9 — no silent fallbacks).
    operator_type = str(pe.get("latent_operator_type", "linear"))
    if operator_type not in _SUPPORTED_LATENT_OPERATOR_TYPES:
        raise ValueError(
            f"Unknown latent_operator_type={operator_type!r}; "
            f"supported: {sorted(_SUPPORTED_LATENT_OPERATOR_TYPES)}."
        )
    # Honor a configured operator pool when present, validating every
    # entry against the dispatchable set so a typo'd operator raises at
    # construction instead of degrading to the default pool.
    configured_pool = pe.get("operator_pool")
    if configured_pool is not None:
        pool = [str(op) for op in configured_pool]
        if not pool:
            raise ValueError("physics_eq_ssl.operator_pool must be non-empty.")
        unknown = [op for op in pool if op not in _SUPPORTED_OPERATORS]
        if unknown:
            raise ValueError(
                f"Unknown physics_eq_ssl operator(s) {unknown}; "
                f"supported: {sorted(_SUPPORTED_OPERATORS)}."
            )
        operator_pool = pool
    else:
        operator_pool = _make_operator_pool(device)
    return latent_dim, lambda_var, gamma_var, operator_type, operator_pool
