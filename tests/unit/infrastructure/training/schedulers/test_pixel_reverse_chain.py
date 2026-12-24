"""The shared pixel reverse chain: conditioning concat and the shape contract."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.schedulers.diffusion_scheduler import DiffusionScheduler
from spectramr.infrastructure.training.schedulers.pixel_reverse_chain import (
    concat_input_condition,
    sample_pixel_chain,
)


def test_the_condition_is_resized_onto_the_noised_grid_and_appended() -> None:
    noised, condition = torch.zeros(2, 1, 8, 6), torch.ones(2, 1, 4, 3)
    joined = concat_input_condition(noised, condition)
    assert joined.shape == (2, 2, 8, 6)
    assert torch.equal(joined[:, 1], torch.ones(2, 8, 6))


def test_a_batch_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="batch-size mismatch"):
        concat_input_condition(torch.zeros(2, 1, 4, 4), torch.zeros(1, 1, 4, 4))


@pytest.mark.parametrize("steps", [None, 3])
def test_a_wrongly_shaped_network_output_raises(steps) -> None:
    scheduler = DiffusionScheduler(num_timesteps=10, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="expected"):
        sample_pixel_chain(
            scheduler,
            horizon=10,
            steps=steps,
            shape=(1, 1, 4, 4),
            predict=lambda x, t: torch.zeros(1, 2, 4, 4),
            x0_prediction=False,
        )


def test_project_runs_after_every_step_and_last_sees_minus_one() -> None:
    scheduler = DiffusionScheduler(num_timesteps=10, device=torch.device("cpu"))
    seen: list[int] = []
    sample_pixel_chain(
        scheduler,
        horizon=10,
        steps=3,
        shape=(1, 1, 4, 4),
        predict=lambda x, t: torch.zeros_like(x),
        x0_prediction=False,
        project=lambda x, t_prev: seen.append(t_prev) or x,
    )
    assert seen[-1] == -1 and len(seen) == 3
