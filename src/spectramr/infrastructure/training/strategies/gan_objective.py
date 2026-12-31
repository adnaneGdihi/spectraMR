"""The adversarial loss computer's generator side, under the name the step engine calls."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.models.losses.computers.base import LossOutput


class GeneratorObjective:
    """``computer.compute`` is ``compute_generator_loss``: the critic arrives as a pair kwarg."""

    def __init__(self, computer: Any) -> None:
        self._computer = computer

    @property
    def weight_table(self) -> Any:
        return self._computer.weight_table

    @property
    def scheduled_weights(self) -> Any:
        return self._computer.scheduled_weights

    def applied_weight(self, loss_name: str, *, epoch: int, iteration: int) -> float:
        return self._computer.applied_weight(loss_name, epoch=epoch, iteration=iteration)

    def compute(self, pred: torch.Tensor, target: Any, **kwargs: Any) -> LossOutput:
        return self._computer.compute_generator_loss(pred=pred, target=target, **kwargs)
