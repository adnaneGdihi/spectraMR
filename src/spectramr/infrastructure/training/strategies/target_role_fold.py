"""The image-loss fold of a diffusion-family strategy that declares its step to the engine."""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.protocols import (
    DeclaredLossComputer,
    LossTerm,
)
from spectramr.infrastructure.training.strategies.loss_folding import canonical_loss_name
from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    TARGET_ROLE,
    declared_loss_roles,
)


def target_role_computer(
    strategy: Any, terms: tuple[LossTerm, ...]
) -> tuple[DeclaredLossComputer, dict[str, Any]]:
    """A ``_step_computer`` that folds only ``role: target`` image entries onto the pair.

    K-space and complex entries never meet the image tensors these strategies grade.
    """
    computer, losses = InlineObjectiveMixin._step_computer(strategy, terms)
    if losses:
        roles = declared_loss_roles(strategy.config)
        losses = {
            name: module
            for name, module in losses.items()
            if roles.get(canonical_loss_name(name)) == TARGET_ROLE
        }
    return computer, losses
