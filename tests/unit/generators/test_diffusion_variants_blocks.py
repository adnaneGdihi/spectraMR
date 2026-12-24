"""The shared residual block is an identity-plus-branch map that keeps its shape."""

import torch

from spectramr.models.generators.diffusion_variants_blocks import _ResBlock


def test_resblock_adds_its_branch_to_the_input() -> None:
    block = _ResBlock(8)
    x = torch.randn(2, 8, 4, 4)
    assert block(x).shape == x.shape
    assert torch.allclose(block(x), x + block.block(x))
