"""ReconFormer mixes neighbouring windows and accepts rectangular images."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.transformer.recon_former import ReconFormer, ReconSwinBlock


def _touched(shift: int) -> torch.Tensor:
    """Which positions of a 12x12 map the output at (3, 3) depends on (window 4)."""
    torch.manual_seed(0)
    block = ReconSwinBlock(8, 2, window_size=4, shift_size=shift)
    x = torch.randn(1, 12, 12, 8, requires_grad=True)
    block(x)[0, 3, 3].sum().backward()
    return x.grad[0].abs().sum(dim=-1) > 0  # ty: ignore[not-subscriptable]


def test_a_shifted_block_mixes_across_the_window_border() -> None:
    plain, shifted = torch.zeros(12, 12, dtype=torch.bool), torch.zeros(12, 12, dtype=torch.bool)
    plain[:4, :4] = True
    shifted[2:6, 2:6] = True
    assert torch.equal(_touched(0), plain)
    assert torch.equal(_touched(2), shifted)


def test_the_cyclic_shift_does_not_join_opposite_edges() -> None:
    block = ReconSwinBlock(8, 2, window_size=4, shift_size=2)
    x = torch.randn(1, 12, 12, 8, requires_grad=True)
    block(x)[0, 0, 0].sum().backward()
    touched = x.grad[0].abs().sum(dim=-1) > 0  # ty: ignore[not-subscriptable]
    assert touched[:2, :2].all() and touched.sum() == 4


def test_the_model_alternates_plain_and_shifted_blocks() -> None:
    model = ReconFormer(embedding_dim=8, depths=(2, 2), num_heads=(2, 2), window_size=4)
    stages = [layer for layer in model.layers if isinstance(layer, torch.nn.Sequential)]
    assert [[b.shift_size for b in stage] for stage in stages] == [[0, 2], [0, 2]]


@pytest.mark.parametrize("size", [(64, 64), (64, 96), (70, 50)])
def test_the_output_keeps_the_input_size(size: tuple[int, int]) -> None:
    model = ReconFormer(embedding_dim=8, depths=(2, 2, 2, 2), num_heads=(2, 2, 2, 2))
    x = torch.randn(2, 2, *size)
    assert model(x).shape == x.shape
