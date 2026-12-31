"""``GeneratorObjective``: the step engine's view of an adversarial loss computer."""

from __future__ import annotations

import torch

from spectramr.infrastructure.training.strategies.gan_objective import GeneratorObjective
from spectramr.models.losses.computers.base import LossOutput
from tests.utils.weight_table_stub import weighted_computer


def test_compute_runs_the_generator_side_and_forwards_every_kwarg() -> None:
    computer = weighted_computer()
    seen: dict = {}
    computer.compute_generator_loss = lambda **kw: (
        seen.update(kw) or LossOutput(total=torch.ones(()), components={})
    )
    objective = GeneratorObjective(computer)
    out = objective.compute(torch.zeros(1), torch.ones(1), discriminator="critic", iteration=3)
    assert out.total == 1 and seen["discriminator"] == "critic" and seen["iteration"] == 3


def test_the_weights_are_read_live_from_the_computer() -> None:
    computer = weighted_computer()
    objective = GeneratorObjective(computer)
    computer.scheduled_weights = {"l1": 0.5}
    assert objective.scheduled_weights == {"l1": 0.5}
    assert objective.weight_table is computer.weight_table
    assert objective.applied_weight("l1", epoch=0, iteration=0) == 0.0
