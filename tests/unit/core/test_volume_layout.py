"""The slice-wise losses share one volume layout: ``[B, C, H, W, D]``."""

import pytest
import torch

from spectramr.core.volume_layout import (
    fold_depth_into_batch,
    from_depth_second,
    mean_over_depth,
    to_depth_second,
    unfold_depth_from_batch,
)
from spectramr.models.losses.hfen_loss import HFENLoss
from spectramr.models.losses.ssim_loss import MSSSIMLoss, SSIMLoss


def test_fold_reads_depth_last_and_restores_per_sample_means():
    x = torch.arange(2 * 1 * 4 * 5 * 3, dtype=torch.float32).reshape(2, 1, 4, 5, 3)
    (folded,), depth = fold_depth_into_batch(x)
    assert depth == 3 and folded.shape == (6, 1, 4, 5)
    assert torch.equal(folded[1], x[0, :, :, :, 1])
    per_slice = folded.mean(dim=(1, 2, 3))
    assert torch.allclose(mean_over_depth(per_slice, depth), x.mean(dim=(1, 2, 3, 4)))


def test_fold_passes_4d_through_and_squeezes_a_depth_second_single_slice():
    x4 = torch.rand(2, 1, 8, 8)
    (same,), depth = fold_depth_into_batch(x4)
    assert same is x4 and depth == 1
    (sq,), depth = fold_depth_into_batch(torch.rand(2, 1, 1, 8, 8))
    assert sq.shape == (2, 1, 8, 8) and depth == 1


@pytest.mark.parametrize("loss_cls", [SSIMLoss, HFENLoss])
def test_a_depth_last_volume_scores_as_the_mean_of_its_slices(loss_cls):
    torch.manual_seed(0)
    pred = torch.rand(2, 1, 32, 32, 3)
    target = torch.rand(2, 1, 32, 32, 3)
    loss = loss_cls()
    volume = loss(pred, target)
    slices = torch.stack([loss(pred[..., k], target[..., k]) for k in range(3)]).mean()
    assert torch.allclose(volume, slices, atol=1e-5)


def test_ms_ssim_scores_a_thin_depth_last_slab():
    """Three slices cannot hold an 11-tap window, so a depth-second reading cannot score this."""
    torch.manual_seed(0)
    pred = torch.rand(1, 1, 192, 192, 3)
    target = torch.rand(1, 1, 192, 192, 3)
    loss = MSSSIMLoss()
    volume = loss(pred, target)
    slices = torch.stack([loss(pred[..., k], target[..., k]) for k in range(3)]).mean()
    assert torch.allclose(volume, slices, atol=1e-5)


@pytest.mark.parametrize("shape", [(2, 3, 6, 4, 5), (2, 3, 6, 4, 1), (2, 3, 1, 4, 5)])
def test_unfold_is_the_inverse_of_fold(shape):
    x = torch.randn(*shape)
    (folded,), _ = fold_depth_into_batch(x)
    assert torch.equal(unfold_depth_from_batch(folded, x.shape), x)


@pytest.mark.parametrize(
    ("rank", "patch", "shape", "feed"),
    [
        (3, (6, 4, 1), None, "slices"),
        (3, (6, 4), None, "slices"),
        (3, "auto", None, "slices"),
        (3, (6, 4, 3), (6, 4, 3), "whole"),
        (3, (6, 4, 2), (6, 4, 3), "patches"),
        (3, (6, 4, 2), None, "patches"),
        (2, (6, 4, 1), None, "whole"),
    ],
)
def test_patch_size_decides_how_a_sample_is_fed(rank, patch, shape, feed):
    from spectramr.core.volume_layout import volume_feed

    assert volume_feed(rank, patch, shape) == feed


@pytest.mark.parametrize(("rank", "patch"), [(2, (6, 4, 3)), (4, (6, 4, 1))])
def test_an_impossible_feed_is_refused(rank, patch):
    from spectramr.core.volume_layout import volume_feed

    with pytest.raises(ValueError):
        volume_feed(rank, patch)


def test_to_and_from_depth_second_round_trip_on_non_cubic_volume():
    x = torch.randn(2, 3, 5, 7, 4)  # H=5, W=7, D=4: no two axes match
    y = to_depth_second(x)
    assert y.shape == (2, 3, 4, 5, 7)
    assert torch.equal(y[1, 2, 3], x[1, 2, :, :, 3])
    assert torch.equal(from_depth_second(y), x)


def test_depth_second_pair_rejects_other_ranks():
    with pytest.raises(ValueError, match="5-D"):
        to_depth_second(torch.rand(2, 1, 8, 8))
    with pytest.raises(ValueError, match="5-D"):
        from_depth_second(torch.rand(2, 1, 8, 8))
