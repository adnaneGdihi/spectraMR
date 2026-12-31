"""``vf_admm_steps`` holds the engine hooks of the VF-ADMM strategy."""

from types import SimpleNamespace

import torch

from spectramr.infrastructure.training.strategies.vf_admm_steps import (
    block_to_complex,
    step_computer,
)


def test_the_block_layout_is_real_then_imaginary() -> None:
    pred = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 4, 1, 1)

    assert block_to_complex(pred).flatten().tolist() == [1 + 3j, 2 + 4j]


def test_an_environment_without_losses_declares_none_to_the_computer() -> None:
    strategy = SimpleNamespace(env=None, loss_computer=object())

    computer, losses = step_computer(strategy, ())

    assert computer is strategy.loss_computer and losses == {}
