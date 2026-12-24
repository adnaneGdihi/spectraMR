"""Tests for the shared small conv blocks in ``models/blocks/conv_bn.py``."""

from __future__ import annotations

import torch

from spectramr.models.blocks.conv_bn import ConvInstanceNormGELU, DoubleConvBNReLU


def test_conv_bn_keeps_spatial_size_and_state_dict_keys() -> None:
    m = ConvInstanceNormGELU(4, 8)
    assert m(torch.randn(2, 4, 16, 16)).shape == (2, 8, 16, 16)
    assert {k: tuple(v.shape) for k, v in m.state_dict().items()} == {
        "block.0.weight": (8, 4, 3, 3),
        "block.0.bias": (8,),
    }


def test_conv_bn_odd_kernel_keeps_spatial_size() -> None:
    assert ConvInstanceNormGELU(1, 2, k=5)(torch.randn(1, 1, 9, 9)).shape == (1, 2, 9, 9)


def test_double_conv_bn_relu_state_dict_keys() -> None:
    m = DoubleConvBNReLU(2, 6)
    assert m(torch.randn(2, 2, 8, 8)).shape == (2, 6, 8, 8)
    assert set(m.state_dict()) == {
        "block.0.weight",
        "block.1.weight",
        "block.1.bias",
        "block.1.running_mean",
        "block.1.running_var",
        "block.1.num_batches_tracked",
        "block.3.weight",
        "block.4.weight",
        "block.4.bias",
        "block.4.running_mean",
        "block.4.running_var",
        "block.4.num_batches_tracked",
    }
