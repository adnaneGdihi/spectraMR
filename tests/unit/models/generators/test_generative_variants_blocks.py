"""The additive coupling layer is invertible and its first half passes through."""

import torch

from spectramr.models.generators.generative_variants_blocks import _InvertibleBlock


def test_coupling_keeps_the_first_half_and_is_invertible() -> None:
    block = _InvertibleBlock(8)
    x = torch.randn(2, 8, 4, 4)
    y = block(x)
    assert torch.equal(y[:, :4], x[:, :4])
    x1, y2 = y[:, :4], y[:, 4:]
    assert torch.allclose(y2 - block.net(x1), x[:, 4:], atol=1e-6)
