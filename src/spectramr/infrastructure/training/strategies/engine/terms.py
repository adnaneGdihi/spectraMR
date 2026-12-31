"""Loss terms a strategy declares for the step engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from spectramr.models.losses.elementary import shared_loss

from .parts import StepContext


def graded_loss(name: str) -> Callable[[StepContext], torch.Tensor]:
    """The registered loss ``name`` between the graded prediction and its target."""
    return lambda ctx: shared_loss(name)(ctx.graded.pred, ctx.target)


def shared_parts(
    compute: Callable[[StepContext], Mapping[str, torch.Tensor]],
) -> Callable[[str], Callable[[StepContext], torch.Tensor]]:
    """The columns of one composite loss, which runs once for all of them.

    Build it with the step's terms, never at setup: it holds the last step's graph.
    """
    last: list[tuple[StepContext, Mapping[str, torch.Tensor]]] = []

    def column(name: str) -> Callable[[StepContext], torch.Tensor]:
        def of(ctx: StepContext) -> torch.Tensor:
            if not last or last[0][0] is not ctx:
                last[:] = [(ctx, compute(ctx))]
            return last[0][1][name]

        return of

    return column


@dataclass(frozen=True, slots=True)
class ValueTerm:
    """``coefficient * of(ctx)``, for a term that reads more than the prediction."""

    name: str
    of: Callable[[StepContext], torch.Tensor]
    coefficient: float = 1.0

    @property
    def weight_key(self) -> None:
        return None

    @property
    def own_weight(self) -> float:
        return 1.0

    @property
    def reported(self) -> bool:
        return self.coefficient != 0

    def compute(self, ctx: StepContext) -> torch.Tensor:
        if self.coefficient == 0:
            return ctx.graded.pred.new_zeros(())
        return self.coefficient * self.of(ctx)


def PredictionTerm(  # noqa: N802 - reads as the term class it builds
    name: str, of: Callable[[torch.Tensor], torch.Tensor], coefficient: float
) -> ValueTerm:
    """``coefficient * of(prediction)``: a :class:`ValueTerm` that reads only the prediction."""
    return ValueTerm(name, lambda ctx: of(ctx.graded.pred), coefficient)


@dataclass(frozen=True, slots=True)
class Term:
    """``of(ctx)`` logged unweighted; ``weight`` says how it enters the total.

    A string is a loss-table entry, a number the strategy's own factor, and ``None`` a
    monitoring column that stays out of the total.
    """

    name: str
    of: Callable[[StepContext], torch.Tensor]
    weight: float | str | None

    @property
    def weight_key(self) -> str | None:
        return self.weight if isinstance(self.weight, str) else None

    @property
    def own_weight(self) -> float | None:
        return None if isinstance(self.weight, str) else self.weight

    @property
    def reported(self) -> bool:
        return True

    def compute(self, ctx: StepContext) -> torch.Tensor:
        return self.of(ctx)
