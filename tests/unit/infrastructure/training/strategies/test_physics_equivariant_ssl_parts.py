"""``physics_equivariant_ssl_parts``: the operator pool and the linear latent operator."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.physics_equivariant_ssl_parts import (
    _SUPPORTED_OPERATORS,
    _LinearLatentOperator,
    _make_operator_pool,
)


def test_the_default_pool_is_the_supported_set() -> None:
    assert set(_make_operator_pool(torch.device("cpu"))) == _SUPPORTED_OPERATORS


def test_a_fresh_latent_operator_is_the_identity() -> None:
    z = torch.randn(3, 5)
    assert torch.equal(_LinearLatentOperator(5)(z), z)
