"""The Q8 falsifier and ghost diagnostics on a synthetic object (CPU, N=64)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.physics.patch_periodicity import (
    fold_patches,
    ghost_ratio,
    image_error_kspace,
    intra_patch_modulation,
    white_modulation_floor,
)

N = 64


def _object() -> torch.Tensor:
    """A compact textured ellipse: smooth, correlated k-space, as in the campaign toy."""
    g = torch.Generator().manual_seed(3)
    yy, xx = torch.meshgrid(torch.arange(N) - N // 2, torch.arange(N) - N // 2, indexing="ij")
    noise = torch.randn(N, N, generator=g).to(torch.complex64)
    tex = ifft2c(fft2c(noise) * torch.exp(-(xx**2 + yy**2) / 50.0)).real
    support = ((xx / 20.0) ** 2 + (yy / 25.0) ** 2 < 1).float()
    return (support * (1.0 + 0.5 * tex / tex.std())).to(torch.complex64)


def _edge_deficit(patch: int, depth: float = 0.1) -> torch.Tensor:
    """A shared head that under-predicts the tile-edge bins, tiled over the grid."""
    h = torch.ones(patch, patch)
    h[0, :] -= depth
    h[-1, :] -= depth
    h[:, 0] -= depth
    h[:, -1] -= depth
    return h.repeat(N // patch, N // patch)


def _smooth3x3(gain: torch.Tensor) -> torch.Tensor:
    """One circular 3x3 box smoothing of the gain field (what a conv tail can do)."""
    padded = F.pad(gain[None, None], (1, 1, 1, 1), mode="circular")
    return F.conv2d(padded, torch.full((1, 1, 3, 3), 1.0 / 9.0))[0, 0]


def _white(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(N, N, generator=g), torch.randn(N, N, generator=g))


@pytest.mark.parametrize("patch", [4, 8])
def test_periodic_head_error_turns_the_falsifier_red(patch: int) -> None:
    k = fft2c(_object())
    gain = _edge_deficit(patch)
    floor = white_modulation_floor((N, N), patch)
    assert float(intra_patch_modulation(k * (gain - gain.mean()), patch)) > 5 * floor


@pytest.mark.parametrize("patch", [4, 8])
def test_white_error_stays_green(patch: int) -> None:
    floor = white_modulation_floor((N, N), patch)
    assert float(intra_patch_modulation(_white(0), patch)) < 2 * floor


def test_radial_envelope_alone_stays_green() -> None:
    """White error shaped by 1/|k|: the envelope piles energy into the tiles at DC."""
    yy, xx = torch.meshgrid(torch.arange(N) - N // 2, torch.arange(N) - N // 2, indexing="ij")
    err = _white(1) / (1.0 + torch.sqrt(xx.float() ** 2 + yy.float() ** 2))
    assert float(intra_patch_modulation(err, 8)) < 2 * white_modulation_floor((N, N), 8)


@pytest.mark.parametrize("patch", [4, 8])
def test_systematic_head_response_makes_copies_at_n_over_p(patch: int) -> None:
    point = torch.zeros(N, N, dtype=torch.complex64)
    point[N // 2, N // 2] = 1.0
    err_img = ifft2c(fft2c(point) * (_edge_deficit(patch) - 1.0)).abs().square()
    lattice = err_img[N // 2 % (N // patch) :: N // patch, N // 2 % (N // patch) :: N // patch]
    assert float(lattice.sum() / err_img.sum()) > 0.999


@pytest.mark.parametrize("patch", [4, 8])
def test_ghost_ratio_separates_a_head_response_from_white_error(patch: int) -> None:
    k = fft2c(_object())
    err_k = k * (_edge_deficit(patch) - 1.0)
    white = _white(2) * float(err_k.abs().square().mean().sqrt() / 2**0.5)
    assert float(ghost_ratio(err_k, k, patch)) > 1e-3
    assert float(ghost_ratio(err_k, k, patch)) > 10 * float(ghost_ratio(white, k, patch))


# Measured true-copy reductions on this construction: 9.00x at p=4, 2.94x at p=8. The Q8 toy's
# 3-9x is not reached at p=8 here, so each is pinned rather than held to a 3x floor.
@pytest.mark.parametrize(("patch", "measured"), [(4, 9.00), (8, 2.94)])
def test_circular_3x3_smoothing_reduces_the_copy_energy(patch: int, measured: float) -> None:
    k = fft2c(_object())
    gain = _edge_deficit(patch)
    raw = ghost_ratio(k * (gain - 1.0), k, patch)
    smoothed = ghost_ratio(k * (_smooth3x3(gain) - 1.0), k, patch)
    reduction = float(raw) / float(smoothed)
    assert reduction > 1.0
    assert reduction == pytest.approx(measured, rel=0.02)


def test_weighted_zero_shift_under_reads_the_copies_with_dc_on_a_tile_corner() -> None:
    """Subtracting the |ref|^2-weighted mean gain is the residual after a global rescale."""
    patch = 8
    assert (N // 2) % patch == 0  # the default even grid puts DC on a tile corner
    k = fft2c(_object())
    err_k = k * (_edge_deficit(patch) - 1.0)
    ref_power = fold_patches(k.abs().square(), patch).sum(dim=(-4, -3))
    cross = fold_patches(k.conj() * err_k, patch).sum(dim=(-4, -3))
    gain = cross / ref_power
    weighted = cross.sum() / ref_power.sum()
    residual = float((ref_power * (gain - weighted).abs().square()).sum() / ref_power.sum())
    assert residual < 0.9 * float(ghost_ratio(err_k, k, patch))


def test_a_mask_whose_period_divides_the_patch_reads_red_without_a_head() -> None:
    """Equispaced lines with R | p and zero error on measured lines: the mask confound."""
    err = _white(4)
    err[:, ::4] = 0  # measured lines carry no error
    assert float(intra_patch_modulation(err, 4)) > 5 * white_modulation_floor((N, N), 4)


def test_global_gain_is_not_a_ghost() -> None:
    k = fft2c(_object())
    assert float(ghost_ratio(0.1 * k, k, 8)) < 1e-10


def test_batched_values_match_per_slice_values() -> None:
    img = torch.stack([_object(), _object().flip(-1)]).unsqueeze(1)  # [D, C, H, W]
    gain = _edge_deficit(8)
    pred = ifft2c(fft2c(img) * gain).abs()
    err_k, ref_k = image_error_kspace(pred, img.abs())
    batched_mod = intra_patch_modulation(err_k, 8)
    batched_ghost = ghost_ratio(err_k, ref_k, 8)
    assert batched_mod.shape == batched_ghost.shape == (2, 1)
    for d in range(2):
        assert torch.allclose(batched_mod[d], intra_patch_modulation(err_k[d], 8))
        assert torch.allclose(batched_ghost[d], ghost_ratio(err_k[d], ref_k[d], 8))


@pytest.mark.parametrize("patch", [1, 5])
def test_a_patch_that_does_not_tile_the_grid_raises(patch: int) -> None:
    with pytest.raises(ValueError):
        intra_patch_modulation(_white(0), patch)
    with pytest.raises(ValueError):
        ghost_ratio(_white(0), _white(1), patch)


def test_mismatched_shapes_raise() -> None:
    with pytest.raises(ValueError, match="differ"):
        ghost_ratio(_white(0), _white(1)[:32], 8)
