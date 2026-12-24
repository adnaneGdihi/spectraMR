"""``UnifiedUpsampleBlock`` refuses an activation name it does not build."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.models.blocks.upsampling import UnifiedUpsampleBlock  # noqa: E402


def test_unknown_activation_raises_instead_of_building_relu():
    with pytest.raises(ValueError, match="Unknown activation"):
        UnifiedUpsampleBlock(4, 4, activation="gelu")


@pytest.mark.parametrize("activation", ["relu", "leaky", "none"])
def test_declared_activations_build(activation):
    block = UnifiedUpsampleBlock(4, 4, activation=activation)
    assert block(torch.randn(1, 4, 8, 8)).shape == (1, 4, 16, 16)
