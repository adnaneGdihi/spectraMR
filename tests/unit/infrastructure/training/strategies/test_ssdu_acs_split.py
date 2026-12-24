"""``acs_lines``: the central phase-encode lines stay in Lambda and are never held out."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.robust_ssdu import split_acquired_mask

H, W = 16, 24  # non-square: a swapped axis cannot pass


def _acquired() -> torch.Tensor:
    acquired = (torch.rand(3, 1, H, W, generator=torch.Generator().manual_seed(5)) > 0.4).float()
    acquired[..., W // 2 - 4 : W // 2 + 4] = 1.0
    acquired[..., H // 2 - 4 : H // 2 + 4, :] = 1.0
    return acquired


@pytest.mark.parametrize("density", [{}, {"split_density": "gaussian", "split_density_std": 0.3}])
@pytest.mark.parametrize(("axis", "acs"), [(-1, 6), (-1, 5), (-2, 4), (-2, 1)])
def test_theta_never_enters_the_acs_block_and_keeps_its_exact_count(density, axis, acs) -> None:
    acquired = _acquired()
    lams, thetas = split_acquired_mask(
        acquired,
        0.4,
        torch.Generator().manual_seed(0),
        num_splits=4,
        acs_lines=acs,
        phase_encode_axis=axis,
        **density,
    )
    size = W if axis == -1 else H
    start = size // 2 - acs // 2
    block = torch.zeros(H, W, dtype=torch.bool)
    if axis == -1:
        block[:, start : start + acs] = True
    else:
        block[start : start + acs, :] = True
    assert block[H // 2, W // 2], "the centred DC sample is inside the block"
    assert float((thetas * block).sum()) == 0.0
    assert torch.equal((lams * block), (acquired * block).expand_as(lams))
    assert torch.equal(lams + thetas, acquired.expand_as(thetas))
    expected = torch.round(0.4 * acquired.flatten(1).sum(1))
    assert torch.equal(thetas.flatten(2).sum(2), expected.expand(4, 3))


def test_without_the_block_the_same_draw_does_hold_central_lines_out() -> None:
    """Planted: the assertion above is not vacuous for this mask and seed."""
    _, thetas = split_acquired_mask(
        _acquired(), 0.4, torch.Generator().manual_seed(0), num_splits=4
    )
    assert float(thetas[..., W // 2 - 3 : W // 2 + 3].sum()) > 0


def test_a_block_wider_than_the_mask_raises() -> None:
    with pytest.raises(ValueError, match=f"acs_lines={W + 1} is larger than the {W} phase-encode"):
        split_acquired_mask(torch.ones(1, 1, H, W), 0.4, acs_lines=W + 1)
    with pytest.raises(ValueError, match=f"larger than the {H} phase-encode"):
        split_acquired_mask(torch.ones(1, 1, H, W), 0.4, acs_lines=W, phase_encode_axis=-2)


def test_a_block_that_leaves_too_little_acquired_support_raises() -> None:
    """Lines 8..15 acquired; a 6-line block leaves 2 of 8 lines, short of a 40% Theta."""
    acquired = torch.zeros(2, 1, H, W)
    acquired[..., 8:16] = 1.0
    with pytest.raises(ValueError, match="acs_lines=6 is larger than the acquired support"):
        split_acquired_mask(acquired, 0.4, acs_lines=6)
    split_acquired_mask(acquired, 0.4, acs_lines=4)  # 4 of 8 lines left: 40% fits
    # The first-step-only check: skipped, the split fills what it can and never enters the block.
    _, theta = split_acquired_mask(acquired, 0.4, acs_lines=6, check_support=False)
    assert float(theta[..., 9:15].sum()) == 0.0


@pytest.mark.parametrize("bad", [-1, 2.0, True])
def test_an_invalid_block_or_axis_raises(bad) -> None:
    acquired = torch.ones(1, 1, H, W)
    with pytest.raises(ValueError, match="acs_lines must be an integer >= 0"):
        split_acquired_mask(acquired, 0.4, acs_lines=bad)
    with pytest.raises(ValueError, match="phase_encode_axis must be -1 or -2"):
        split_acquired_mask(acquired, 0.4, acs_lines=2, phase_encode_axis=0)
