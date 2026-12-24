"""The ACS box: the whole run through DC on 1-D line masks, and a raise on anything else."""

from __future__ import annotations

import pytest
import torch

from spectramr.models.generators.acs_box import acs_box_defined, centre_acs_box, require_acs_box

N = 256


def _columns(line: torch.Tensor, h: int = N) -> torch.Tensor:
    """``[N]`` line flags -> a ``[1, 1, h, N]`` plane whose lines are columns (PE along W)."""
    return line.view(1, 1, 1, -1).expand(1, 1, h, -1).clone()


def _cohort_line(lo: int, hi: int) -> torch.Tensor:
    """The cohort's centre run ``lo..hi`` plus outer lines that never touch it."""
    line = torch.zeros(N)
    line[lo : hi + 1] = 1
    line[: lo - 1 : 5] = 1
    line[hi + 2 :: 5] = 1
    return line


@pytest.mark.parametrize(
    ("lo", "hi", "width"),
    [(118, 131, 14), (126, 131, 6), (126, 130, 5)],
    ids=["R2", "R8", "R16_R32"],
)
@pytest.mark.parametrize("transpose", [False, True])
def test_the_cohort_centre_runs_are_kept_whole(
    lo: int, hi: int, width: int, transpose: bool
) -> None:
    plane = _columns(_cohort_line(lo, hi))
    expected = torch.zeros(N)
    expected[lo : hi + 1] = 1
    box_line = expected.view(1, 1, 1, N).expand(1, 1, N, N)
    if transpose:
        plane, box_line = plane.transpose(-1, -2), box_line.transpose(-1, -2)
    box = centre_acs_box(plane)
    assert torch.equal(box, box_line)
    readout = box[0, 0, N // 2] if transpose else box[0, 0, :, N // 2]
    assert int(readout.sum()) == N and int(box[0, 0].amax(dim=int(transpose)).sum()) == width


def test_a_fully_sampled_odd_plane_is_its_own_box() -> None:
    full = torch.ones(2, 1, 17, 24)
    assert torch.equal(centre_acs_box(full), full)
    assert torch.equal(centre_acs_box(full.transpose(-1, -2)), full.transpose(-1, -2))


def test_each_sample_reads_its_own_line_axis() -> None:
    line = torch.zeros(32)
    line[14:19] = 1
    cols = line.view(1, 32).expand(32, 32)
    plane = torch.stack([cols, cols.T])[:, None].clone()
    box = centre_acs_box(plane)
    assert torch.equal(box[0, 0], cols) and torch.equal(box[1, 0], cols.T)
    assert bool(acs_box_defined(plane).all())


def test_a_2d_mask_with_full_centre_lines_has_no_box() -> None:
    """Centre row and column full plus spokes: the old per-axis rule returned the whole plane."""
    plane = torch.zeros(1, 1, 32, 32)
    plane[..., 16, :] = 1
    plane[..., :, 16] = 1
    plane[..., torch.arange(32), torch.arange(32)] = 1
    assert not bool(centre_acs_box(plane).any())
    with pytest.raises(ValueError, match="e2e_varnet_sens_maps: provided"):
        require_acs_box(plane)


def test_an_unacquired_dc_line_has_no_box() -> None:
    line = torch.zeros(32)
    line[10:16] = 1
    line[17:22] = 1
    plane = _columns(line, h=32)
    assert not bool(centre_acs_box(plane).any())
    with pytest.raises(ValueError, match=r"samples \[0\]"):
        require_acs_box(plane)


def test_a_disc_has_no_box() -> None:
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    disc = (((yy - 16) ** 2 + (xx - 16) ** 2) <= 9).float()[None, None]
    assert not bool(acs_box_defined(disc).any())
    with pytest.raises(ValueError, match="e2e_varnet_sens_maps"):
        require_acs_box(disc)


def test_the_box_is_built_on_the_mask_device() -> None:
    plane = torch.empty(2, 1, 16, 16, device="meta")
    box = centre_acs_box(plane)
    assert box.device.type == "meta" and box.shape == plane.shape
