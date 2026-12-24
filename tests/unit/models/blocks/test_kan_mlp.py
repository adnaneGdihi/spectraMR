"""KANMLP stacks KANLayers; it lives apart from the layer."""

import pytest
import torch

from spectramr.models.blocks.kan_layer import KANLayer
from spectramr.models.blocks.kan_mlp import KANMLP


def test_kanmlp_stacks_layers_and_keeps_batch() -> None:
    net = KANMLP([4, 6, 2])
    assert all(isinstance(layer, KANLayer) for layer in net.layers)
    assert net(torch.randn(5, 4)).shape == (5, 2)


def test_kanmlp_needs_two_dims() -> None:
    with pytest.raises(ValueError, match="at least input and output"):
        KANMLP([4])
