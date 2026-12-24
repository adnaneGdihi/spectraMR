"""Unit tests for the PMA-VarNet global forward operator (m4raw topology).

Covers the regression contract hardened by the WS-4 physics review:

* ``apply_rigid_transform`` advertises a ``theta: torch.Tensor | None``
  contract and must pass the image through unchanged when ``theta is None``.
"""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.m4_operator import apply_rigid_transform


def test_apply_rigid_transform_none_theta_passthrough():
    """theta=None is a supported (pass-through) input per the new annotation."""
    x = torch.randn(1, 1, 4, 4)
    out = apply_rigid_transform(x, None)
    assert torch.equal(out, x)
