"""One owner of the two shapes a flow mask can have."""

import pytest
import torch

from spectramr.core.flow_masks import interior, over_phases, velocity_masks

B, D, T, GRID = 2, 3, 4, (5, 6)


def test_fixed_walls_serve_one_phase_and_moving_walls_all():
    still, moves = torch.rand(B, *GRID), torch.rand(B, T, *GRID)
    kw = {"frames": T, "grid": GRID}
    assert torch.equal(over_phases(still, moving=False, **kw), still[:, None])
    assert over_phases(moves, moving=True, **kw) is moves


@pytest.mark.parametrize(
    ("shape", "moving"),
    [
        ((B, T, *GRID), False),  # a phase axis that no config declared
        ((B, *GRID), True),
        ((B, 1, *GRID), True),  # would broadcast to every phase
        ((B, T + 1, *GRID), True),
        ((B, 1, 6), False),
        ((B, 6, 5), False),
    ],
)
def test_a_mask_that_does_not_fit_the_config_is_refused_by_name(shape, moving):
    with pytest.raises(ValueError, match=r"plane: the config declares (moving|fixed) walls"):
        over_phases(torch.ones(shape), moving=moving, frames=T, grid=GRID, name="plane")


@pytest.mark.parametrize("moving", [False, True])
def test_the_masks_of_a_batch_take_their_shape_from_the_velocity(moving):
    phases = (T,) if moving else ()
    batch = {
        "vessel_mask": torch.rand(B, *phases, *GRID),
        "inlet_mask": torch.rand(B, D, *phases, *GRID),
    }
    velocity = torch.zeros(B, D, T, *GRID)
    got = velocity_masks(batch.get, velocity, moving=moving)
    assert set(got) == set(batch)
    n = T if moving else 1
    assert got["vessel_mask"].shape == (B, n, *GRID) and got["inlet_mask"].shape == (B, D, n, *GRID)
    with pytest.raises(ValueError, match="vessel_mask"):
        velocity_masks(batch.get, velocity, moving=not moving)


def test_the_interior_leaves_out_walls_and_cut_ends_but_not_the_border_of_the_grid():
    mask = torch.zeros(2, 6, 7, 8)
    mask[0, :, 2:5, 0:5] = 0.3  # runs through the first axis, is cut in the last one
    want = torch.zeros_like(mask, dtype=torch.bool)
    want[0, :, 3, 0:4] = True
    assert torch.equal(interior(mask), want)
    assert torch.equal(interior(mask[:1, :1, 3:4]), want[:1, :1, 3:4])  # one voxel along an axis
