"""Position tables refit to another grid: resampled in image space, centred in k-space."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.transformer_positions import (
    LearnedPositions,
    LinePositions,
    centre_fit,
)

DIM = 4


def _ramp(n: int) -> torch.Tensor:
    return torch.arange(n, dtype=torch.float32).view(1, 1, n).expand(1, DIM, n).clone()


@pytest.mark.parametrize("n", [1, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("ref", [8, 9])
def test_centre_fit_keeps_the_dc_bin_on_the_dc_bin(ref: int, n: int) -> None:
    """``fft2c`` puts DC at ``n // 2``; the fitted table must carry the reference DC code there."""
    out = centre_fit(_ramp(ref), (n,))
    assert out.shape == (1, DIM, n)
    assert out[0, 0, n // 2] == ref // 2


@pytest.mark.parametrize(("ref", "size"), [((8,), (12,)), ((8, 8), (16, 16)), ((8, 8), (4, 12))])
def test_a_grid_larger_than_the_table_raises_naming_both_sizes(ref: tuple, size: tuple) -> None:
    """PLANTED: edge replication gave 256 tokens 64 codes; one oversize axis is enough."""
    with pytest.raises(ValueError, match=r"model_kwargs\.image_size") as err:
        centre_fit(torch.zeros(1, DIM, *ref), size)
    assert str(size) in str(err.value) and str(ref) in str(err.value)


def test_the_exact_size_returns_the_table_unchanged() -> None:
    table = torch.randn(1, DIM, 8, 9, generator=torch.Generator().manual_seed(0))
    assert torch.equal(centre_fit(table, (8, 9)), table)


@pytest.mark.parametrize("size", [(1, 2), (4, 7), (5, 9), (8, 3)])
def test_a_crop_takes_the_centred_window_of_a_seeded_table(size: tuple) -> None:
    table = torch.randn(1, DIM, 8, 9, generator=torch.Generator().manual_seed(1))
    (h, w), (rh, rw) = size, (8, 9)
    r0, c0 = rh // 2 - h // 2, rw // 2 - w // 2
    want = table[:, :, r0 : r0 + h, c0 : c0 + w]
    assert torch.equal(centre_fit(table, size), want)


def test_centre_fit_crops_symmetrically_in_2d() -> None:
    table = torch.arange(64, dtype=torch.float32).view(1, 1, 8, 8)
    assert torch.equal(centre_fit(table, (4, 4)), table[:, :, 2:6, 2:6])


def test_kspace_positions_are_centred_not_stretched() -> None:
    """PLANTED: bilinear stretching gives each frequency another frequency's code."""
    pos = LearnedPositions(DIM, reference_grid=8, feature_domain="kspace")
    image = LearnedPositions(DIM, reference_grid=8, feature_domain="image")
    image.load_state_dict(pos.state_dict())
    table = pos.table
    got = pos((4, 4)).transpose(1, 2).reshape(1, DIM, 4, 4)
    assert torch.equal(got, table[:, :, 2:6, 2:6])
    assert not torch.allclose(image((4, 4)), pos((4, 4)))


def test_image_positions_resample_and_the_native_grid_is_untouched() -> None:
    pos = LearnedPositions(DIM, reference_grid=8, feature_domain="image")
    assert torch.equal(pos((8, 8)), pos.table.flatten(2).transpose(1, 2))
    assert pos((4, 4)).shape == (1, 16, DIM)


def test_line_positions_refit_about_the_centre_line() -> None:
    pos = LinePositions(DIM, 8)
    assert torch.equal(pos(8), pos.table)
    assert torch.equal(pos(4), pos.table[:, 2:6])


def test_more_lines_or_tokens_than_the_table_raise() -> None:
    with pytest.raises(ValueError, match=r"\(12,\) exceeds .*\(8,\)"):
        LinePositions(DIM, 8)(12)
    with pytest.raises(ValueError, match=r"\(8, 16\) exceeds .*\(8, 8\)"):
        LearnedPositions(DIM, reference_grid=8, feature_domain="kspace")((8, 16))
    image = LearnedPositions(DIM, 8, "image")((8, 16))  # resampled, not cropped
    assert image.shape == (1, 128, DIM)


def test_an_unknown_domain_raises() -> None:
    with pytest.raises(ValueError, match="feature_domain"):
        LearnedPositions(DIM, 8, "frequency-ish")


def test_both_tables_declare_the_position_weight_decay_category() -> None:
    assert LearnedPositions.weight_decay_category == "position"
    assert LinePositions.weight_decay_category == "position"
