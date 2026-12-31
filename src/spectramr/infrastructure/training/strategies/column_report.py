"""A step reporter built from a function of the step context."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.engine import StepContext


@dataclass(frozen=True, slots=True)
class ColumnsReport:
    """The columns ``columns(ctx)`` returns; their names may depend on the forward."""

    columns: Callable[[StepContext], Mapping[str, Any]]

    def report(self, ctx: StepContext) -> Mapping[str, Any]:
        return self.columns(ctx)


def graded_metrics_report(strategy: Any) -> ColumnsReport:
    """The configured training metrics of the graded pair, throttled by the live loop iteration."""
    # ``strategy.env.step`` is frozen at 0, so it would score every step.
    return ColumnsReport(
        lambda ctx: strategy._compute_training_metrics(
            pred=ctx.graded.pred,
            target=ctx.target,
            config=strategy.config,
            current_step=resolve_loop_iteration(strategy),
        )
    )
