"""Run the production step of a strategy that computes its own objective, without a full env."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.training.loop_state import LoopState
from tests.utils.weight_table_stub import weight_table


def inline_strategy(
    cls: type, model: Any, weights: dict[str, float] | None = None, **attrs: Any
) -> Any:
    """``cls`` without its ``__init__``: ``weights`` is the loss table, ``attrs`` what setup binds."""
    strategy = object.__new__(cls)
    strategy.loop_state = LoopState()
    strategy.device, strategy.config = torch.device("cpu"), None
    strategy.env = SimpleNamespace(generator=model, losses=attrs.pop("losses", None))
    strategy._loss_weight_table = weight_table(weights or {})
    for name, value in attrs.items():
        setattr(strategy, name, value)
    return strategy


def inline_step(strategy: Any, batch: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
    """The losses of one step on ``batch``, passed the way the orchestrator passes it."""
    return strategy._compute_losses_impl(
        input_batch=batch["input"], target_batch=batch["target"], epoch=0, batch=batch, **kwargs
    )
