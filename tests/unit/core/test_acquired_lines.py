"""``core.acquired_lines``: the one acquired-line rule, on synthetic k-space with zeroed lines."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.acquired_lines import (
    acquirable_bins,
    acquired_lines,
    acquired_windows,
    support_mismatch,
)
from spectramr.models.diffusion import acquired_line_budget

B, C, H, W = 2, 3, 12, 20


def _scan(line_dim: int, zeroed: list[int], seed: int = 0) -> torch.Tensor:
    """``[B, C, H, W]`` complex k-space whose ``zeroed`` lines along ``line_dim`` are exact zeros."""
    g = torch.Generator().manual_seed(seed)
    k = torch.complex(torch.randn(B, C, H, W, generator=g), torch.randn(B, C, H, W, generator=g))
    index = [slice(None)] * 4
    index[line_dim] = zeroed
    k[tuple(index)] = 0
    return k


@pytest.mark.parametrize(("line_dim", "zeroed"), [(-1, [0, 1, 17, 18, 19]), (-2, [0, 11])])
def test_lines_match_the_budget_rule_on_a_non_square_plane(line_dim, zeroed) -> None:
    k = _scan(line_dim, zeroed)
    lines = acquired_lines(k, line_dim)
    n = W if line_dim == -1 else H
    assert lines.shape == (B, n)
    expected = torch.ones(n, dtype=torch.bool)
    expected[zeroed] = False
    assert torch.equal(lines, expected.expand(B, n))


@pytest.mark.parametrize(("line_dim", "zeroed"), [(-1, [0, 1, 19]), (-2, [5])])
def test_acquirable_bins_equal_the_energy_rule_they_replace(line_dim, zeroed) -> None:
    """The metric's previous ``|k|^2`` rule, kept here as the characterisation."""
    k = _scan(line_dim, zeroed)
    energy = k.abs().pow(2).sum(dim=1)
    old = (energy.sum(dim=-1) > 0)[:, :, None] & (energy.sum(dim=-2) > 0)[:, None, :]
    assert torch.equal(acquirable_bins(k), old)


@pytest.mark.parametrize(("line_dim", "zeroed"), [(-1, [0, 1, 18, 19]), (-2, [0, 1, 11])])
def test_input_and_target_support_agree_before_the_rung_mask(line_dim, zeroed) -> None:
    target = _scan(line_dim, zeroed, seed=1)
    measurement = _scan(line_dim, zeroed, seed=2)
    assert not support_mismatch(measurement, target, line_dim).any()


def test_a_line_present_on_one_side_only_is_reported_per_sample() -> None:
    target = _scan(-1, [0, 19])
    measurement = target.clone()
    measurement[1, :, :, 5] = 0
    assert support_mismatch(measurement, target, -1).tolist() == [False, True]


def test_unknown_line_dim_raises() -> None:
    with pytest.raises(ValueError, match="line_dim"):
        acquired_lines(_scan(-1, []), 1)


def test_mismatched_planes_raise() -> None:
    with pytest.raises(ValueError, match="plane"):
        support_mismatch(_scan(-1, []), _scan(-1, [])[..., :-1], -1)


def test_the_budget_module_no_longer_defines_a_second_acquired_lines_rule() -> None:
    assert not hasattr(acquired_line_budget, "acquired_lines_of")
    assert "acquired_lines_of" not in acquired_line_budget.__all__


def test_each_item_has_its_own_acquired_window() -> None:
    bins = torch.zeros(2, 6, 8, dtype=torch.bool)
    bins[0, :, 2:5] = True
    bins[1, 1:3, 3:7] = True
    assert acquired_windows(bins) == [
        (slice(0, 6), slice(2, 5)),
        (slice(1, 3), slice(3, 7)),
    ]


def test_a_nan_keeps_the_bins_of_the_two_line_rules() -> None:
    k = torch.ones((2, 3, 6, 5), dtype=torch.complex64)
    k[..., 1, :] = 0
    k[0, 1, 2, 3] = torch.nan
    rows, cols = acquired_lines(k, -2), acquired_lines(k, -1)
    assert torch.equal(acquirable_bins(k), rows[:, :, None] & cols[:, None, :])
