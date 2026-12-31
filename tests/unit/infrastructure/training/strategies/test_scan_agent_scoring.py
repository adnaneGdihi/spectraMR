"""``best_single`` is chosen on training patients, never on the scored ones."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.strategies.scan_agent_scoring import best_single


def test_best_single_reads_training_patients_only() -> None:
    seen = []

    def rollout(patients, presets, generator, choose, *, single):
        seen.extend(patients)
        return SimpleNamespace(error=torch.tensor([1.0 - 0.1 * single]))

    objective = SimpleNamespace(
        single=None, rollout=rollout, plan=SeedPlan(master=0),
        agent=SimpleNamespace(selection_patients=3, scanners=None),
        env=SimpleNamespace(menu=SimpleNamespace(
            names=["a", "b"], config=SimpleNamespace(patients=["brain/healthy", "brain/tumour"]))),
    )  # fmt: skip
    assert best_single(objective) == 1
    assert {split for split, _, _ in seen} == {"train"}


def test_the_scoring_draws_repeat_at_every_pass() -> None:
    from spectramr.infrastructure.training.strategies.scan_agent_scoring import _generator

    objective = SimpleNamespace(plan=SeedPlan(master=3))
    first, again = (torch.rand(4, generator=_generator(objective)) for _ in range(2))
    assert torch.equal(first, again)
