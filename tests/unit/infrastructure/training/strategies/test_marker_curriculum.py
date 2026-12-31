"""The privileged curriculum counts markers: it keeps or drops whole Gaussian dots."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.marker_curriculum import marker_keep_mask

_CENTRES = [(10, 12), (12, 45), (30, 30), (50, 10), (52, 50), (40, 58), (24, 8), (6, 28)]


def _dots() -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    dots = [torch.exp(-((y - r) ** 2 + (x - c) ** 2) / 8.0) for r, c in _CENTRES]
    return 0.5 * torch.stack(dots).sum(dim=0)[None, None]


def _kept(mask: torch.Tensor) -> list[bool]:
    return [bool(mask[0, 0, r, c]) for r, c in _CENTRES]


@pytest.mark.parametrize("fraction, count", [(1.0, 8), (0.5, 4), (0.25, 2), (0.0, 0)])
def test_the_fraction_counts_markers(fraction: float, count: int) -> None:
    mask = marker_keep_mask(_dots(), fraction, torch.Generator().manual_seed(0))
    assert sum(_kept(mask)) == count
    assert set(mask.unique().tolist()) <= {0.0, 1.0}


def test_a_marker_is_kept_or_dropped_whole() -> None:
    dots = _dots()
    mask = marker_keep_mask(dots, 0.5, torch.Generator().manual_seed(0))
    for (r, c), kept in zip(_CENTRES, _kept(mask), strict=True):
        assert (mask[0, 0, r - 4 : r + 5, c - 4 : c + 5] == float(kept)).all()


def test_every_marker_is_equally_likely_to_stay() -> None:
    """The first entries in raster order used to stay, so the lower half always went first."""
    gen = torch.Generator().manual_seed(0)
    dots = _dots().expand(400, 1, 64, 64)
    mask = marker_keep_mask(dots, 0.5, gen)
    rates = torch.stack([mask[:, 0, r, c].mean() for r, c in _CENTRES])
    assert (rates - 0.5).abs().max() < 0.1


def test_a_field_without_markers_stays_empty() -> None:
    assert marker_keep_mask(torch.zeros(2, 1, 8, 8), 1.0, torch.Generator()).sum() == 0
