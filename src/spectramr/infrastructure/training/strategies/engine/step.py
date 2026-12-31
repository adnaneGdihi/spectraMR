"""The training step a strategy runs through the engine; bound as ``_compute_losses_impl``."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput


def compute_step_losses(
    self,
    input_batch: Any = None,
    target_batch: Any = None,
    epoch: int = 0,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    """One generator step: ``_plan_step`` gives its inputs and terms, ``_step_engine`` runs them.

    Args:
        input_batch: The input tensor (e.g. an undersampled image or k-space).
        target_batch: The target tensor.
        epoch: Current epoch index.
        **kwargs: The loop's context: ``batch``, ``iteration`` and the batch's own fields.

    Returns:
        A new loss dict holding ``g_total_loss`` and the logged components.
    """
    step = TrainingStepInput(
        input_batch=input_batch,
        target_batch=target_batch,
        epoch=epoch,
        iteration=resolve_loop_iteration(self, kwargs.get("iteration")),
        batch=kwargs.get("batch"),
        extras=kwargs,
    )
    step, terms = self._plan_step(step)
    result = self._step_engine(terms).run(step)
    # Detached: a step no backward follows (validation under enable_grad) would hold its graph.
    self._last_prediction = result.pred.detach()
    grad = result.target is not None and result.target.requires_grad
    self._last_target = result.target.detach() if grad else result.target
    return result.losses
