import torch

from spectramr.models.blocks.volume_nets import (
    decoder_trunk,
    encoder_trunk,
    pad_to_multiple,
    time_embedding,
)


def test_decoder_restores_the_encoder_input_grid():
    z = encoder_trunk(1, 4, 6, levels=2)(torch.randn(1, 1, 8, 8, 12))
    assert z.shape == (1, 6, 2, 2, 3)
    assert decoder_trunk(6, 4, 1, levels=2)(z).shape == (1, 1, 8, 8, 12)


def test_pad_to_multiple_keeps_the_original_voxels():
    x = torch.randn(1, 1, 5, 8, 27)
    padded = pad_to_multiple(x, 4)
    assert padded.shape == (1, 1, 8, 8, 28)
    assert torch.equal(padded[..., :5, :8, :27], x)


def test_time_embedding_separates_times():
    a, b = time_embedding(torch.tensor([0.0, 1.0]), 8)
    assert not torch.allclose(a, b)
