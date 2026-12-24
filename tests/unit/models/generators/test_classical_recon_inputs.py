"""What a solver is handed: the measured mask, and the acquired window it solves in."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.models.generators.classical_recon_inputs import (
    grid_multiple,
    measured_mask,
    solve_in_windows,
)


def test_an_unacquired_column_is_dropped_and_an_all_zero_item_keeps_its_mask() -> None:
    data = torch.ones(2, 1, 4, 4, dtype=torch.complex64)
    data[0, ..., 3] = 0
    data[1] = 0
    mask, bins = measured_mask(data, torch.ones(2, 1, 4, 4))
    assert mask[0, 0, :, 3].abs().max() == 0 and mask[0, 0, :, :3].min() == 1
    assert mask[1].min() == 1 and not bins[1].any()


def _solve(
    columns: slice, multiple: int, full: int = 32
) -> tuple[torch.Tensor, list, torch.Tensor]:
    """A solver that returns its input plus 1, on data acquired in ``columns``."""
    seen: list = []
    data = torch.zeros(1, 1, 8, full, dtype=torch.complex64)
    data[..., columns] = torch.arange(1, columns.stop - columns.start + 1).to(data)

    def reconstruct(x, *, mask):
        seen.append((x, mask))
        return SimpleNamespace(outputs={"kspace": x + 1})

    window = [(slice(0, 8), columns)]
    mask = (data.abs() > 0).float()
    return solve_in_windows(reconstruct, data, mask, window, multiple), seen, data


@pytest.mark.parametrize("columns", [slice(6, 25), slice(0, 19), slice(13, 32)])
def test_an_odd_window_is_solved_on_a_grid_the_wavelet_takes(columns) -> None:
    out, [(x, mask)], data = _solve(columns, 8)
    assert x.shape[-1] == 24 and int((mask[0, 0, 0] > 0).sum()) == 19
    assert torch.equal(out[..., columns], data[..., columns] + 1)
    outside = torch.ones(32, dtype=torch.bool)
    outside[columns] = False
    assert float(out[..., outside].abs().max()) == 0


def test_a_method_without_levels_keeps_the_acquired_window() -> None:
    assert grid_multiple({"lam": 0.1}) == 1 and grid_multiple({"levels": 3}) == 8
    _, [(x, _)], _ = _solve(slice(6, 25), 1)
    assert x.shape[-1] == 19


def test_planted_a_window_no_multiple_fits() -> None:
    with pytest.raises(ValueError, match=r"window of 8 lines .* multiple of 16 .* within 8: lower"):
        _solve(slice(0, 25), 16, full=30)
