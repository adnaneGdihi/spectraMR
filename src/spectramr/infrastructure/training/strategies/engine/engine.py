"""Orchestrates one generator step over injected parts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch

from spectramr.core.step0_probe import report_weighted_terms
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.generator_artifact_hooks import (
    fold_auxiliary_losses,
)
from spectramr.infrastructure.training.strategies.loss_folding import fold_weights
from spectramr.models.losses.weights import LossWeightTable

from .parts import StepContext, StepResult
from .protocols import (
    DeclaredLossComputer,
    InputPreparer,
    LossInputsAdapter,
    LossTerm,
    Predictor,
    StepReporter,
)

TOTAL_LOSS_KEY = "g_total_loss"


class StepEngine:
    """inputs -> predict -> declared losses -> reporters -> strategy terms -> total.

    Declared losses are read at construction, so build the engine once they are final.
    Terms are weighed by the computer's weights; ``weights`` is only for a step
    without a computer. PINN stays in the adapter as a computer kwarg, not a
    ``LossTerm``: a term would change the summation order and skip the computer's
    non-finite check.

    ``run`` returns a new loss dict, so a strategy may hold two steps' losses at once.
    """

    def __init__(
        self,
        *,
        preparer: InputPreparer,
        predictor: Predictor,
        loss_inputs: LossInputsAdapter,
        computer: DeclaredLossComputer | None = None,
        weights: LossWeightTable | None = None,
        declared_losses: Mapping[str, Any] | None = None,
        terms: Sequence[LossTerm] = (),
        reporters: Sequence[StepReporter] = (),
        computes_held_terms: bool = False,
    ) -> None:
        """``declared_losses`` is ``env.losses`` less what ``terms`` weigh (``drop_inline``).

        ``computes_held_terms`` computes and logs a term at weight 0 too, so a total with no
        other live loss stays differentiable while a warm-up holds it.

        Raises:
            ValueError: losses with no computer to apply them, not exactly one of
                ``computer`` and ``weights``, or two terms of one name.
        """
        if declared_losses and computer is None:
            raise ValueError(
                f"declared losses {sorted(declared_losses)} were given without a loss computer"
            )
        if (computer is None) == (weights is None):
            raise ValueError(
                "give exactly one weight source: the computer, or weights without a computer"
            )
        names = [term.name for term in terms]
        if len(set(names)) != len(names):
            raise ValueError(f"loss term names must be unique, got {names}")
        self._preparer = preparer
        self._predictor = predictor
        self._loss_inputs = loss_inputs
        self._weights = weights
        self._computer = computer
        self._declared = dict(declared_losses or {})
        self._terms = tuple(terms)
        self._reporters = tuple(reporters)
        self._computes_held_terms = computes_held_terms

    def run(
        self, step: TrainingStepInput, *, scheduled: Mapping[str, float] | None = None
    ) -> StepResult:
        """One step; ``scheduled`` is the ``loss_schedule`` overrides for a step with no computer.

        Raises:
            ValueError: ``scheduled`` with a computer, which holds ``scheduled_weights``.
        """
        if scheduled is not None and self._computer is not None:
            raise ValueError("set computer.scheduled_weights; the terms read the same overrides")
        prepared = self._preparer.prepare(step)
        prediction = self._predictor.predict(prepared)
        graded = self._loss_inputs.adapt(step, prepared, prediction)

        output = None
        if self._computer is not None:
            output = self._computer.compute(
                pred=graded.pred,
                target=graded.target,
                epoch=step.epoch,
                iteration=step.iteration,
                losses_dict=self._declared,
                **graded.kwargs,
            )
        total = (
            torch.zeros((), dtype=torch.float32, device=graded.pred.device)
            if output is None
            else output.total
        )

        losses: dict[str, torch.Tensor] = {}
        total = fold_auxiliary_losses(None, total, losses, prediction.auxiliary)
        losses[TOTAL_LOSS_KEY] = total  # holds the column's place; set again after the terms
        if output is not None:
            losses.update(output.components)

        ctx = StepContext(step=step, prepared=prepared, prediction=prediction, graded=graded)
        # Reporters first: their columns precede the terms' in the logged order.
        for reporter in self._reporters:
            columns = reporter.report(ctx)
            if taken := sorted(losses.keys() & columns.keys()):
                raise ValueError(f"a reporter would overwrite the recorded columns {taken}")
            losses.update(columns)

        total, applied = self._add_terms(ctx, total, losses, scheduled)
        if output is None and not applied and not prediction.auxiliary:
            raise RuntimeError("no loss computer and no live term: the total is a bare zero")
        losses[TOTAL_LOSS_KEY] = total
        return StepResult(losses=losses, pred=graded.pred, target=graded.target)

    def _add_terms(
        self,
        ctx: StepContext,
        total: torch.Tensor,
        losses: dict[str, torch.Tensor],
        scheduled: Mapping[str, float] | None,
    ) -> tuple[torch.Tensor, int]:
        applied = 0
        for term in self._terms:
            weight = self._weight_of(term, scheduled, ctx.step)
            if weight == 0 and not self._computes_held_terms:
                continue
            if term.name in losses:
                raise ValueError(f"loss term {term.name!r} would overwrite a loss already recorded")
            value = term.compute(ctx)
            if weight is None:
                losses[term.name] = value.detach()
                continue
            if term.reported:
                report_weighted_terms({term.name: (value, weight)})
            losses[term.name] = value.detach()
            total = total + weight * value
            applied += 1
        return total, applied

    def _weight_of(
        self, term: LossTerm, scheduled: Mapping[str, float] | None, step: TrainingStepInput
    ) -> float | None:
        """The term's weight now, None for a monitoring column; raises when declared nowhere."""
        key = term.weight_key
        if key is None:
            return term.own_weight
        computer = self._computer
        table = cast(LossWeightTable, self._weights) if computer is None else computer.weight_table
        overrides = dict((scheduled if computer is None else computer.scheduled_weights) or {})
        plan = fold_weights([key], frozenset(), table, overrides, step.iteration)
        if computer is not None:
            return computer.applied_weight(key, epoch=step.epoch, iteration=step.iteration)
        return plan[0][1] if plan else 0.0
