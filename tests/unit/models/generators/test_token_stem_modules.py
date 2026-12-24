"""The circular tail starts as the identity and the Nyquist pad undoes the crop's shape."""

import torch

from spectramr.models.generators.token_stem_modules import (
    CircularTail,
    OverlapPatchEmbed,
    crop_nyquist,
    pad_nyquist,
)


def test_circular_tail_is_the_identity_at_init() -> None:
    x = torch.randn(1, 3, 6, 6)
    assert torch.equal(CircularTail(3)(x), x)


def test_overlap_embed_tokenises_by_the_patch_stride() -> None:
    assert OverlapPatchEmbed(2, 5, 4)(torch.randn(1, 2, 8, 8)).shape == (1, 5, 2, 2)


def test_pad_puts_zeros_where_crop_dropped_the_nyquist_index() -> None:
    x = torch.randn(1, 1, 5, 5)
    padded = pad_nyquist(crop_nyquist(x))
    assert padded.shape == x.shape
    assert bool((padded[..., 0, :] == 0).all()) and torch.equal(padded[..., 1:, 1:], x[..., 1:, 1:])
