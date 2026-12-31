"""The step engine of a strategy that computes its own objective on its own forward."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.loss_folding import (
    canonical_loss_name,
    declared_folds_image_losses,
    drop_inline,
    fold_skip_set,
    scheduled_overrides,
)
from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    fold_builder_image_losses,
    unpaired_source_terms,
)
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.weights import LossWeightTable, resolve_loss_weight

from ..required_losses import required_losses_for
from .engine import StepEngine
from .parts import LossInputs, Prediction, PreparedInputs
from .protocols import DeclaredLossComputer, LossTerm, StepReporter
from .step import compute_step_losses
from .terms import Term, graded_loss


class FoldedImageLosses:
    """The declared image losses a strategy does not compute itself, as a loss computer.

    Its weights are the arm's loss table under the live schedule, so a term with a
    ``weight_key`` and a folded loss resolve theirs the same way.
    """

    def __init__(
        self,
        table: LossWeightTable,
        scheduled: dict[str, float],
        *,
        target_is_optional: bool = False,
    ) -> None:
        self.weight_table = table
        self.scheduled_weights = scheduled
        self._target_is_optional = target_is_optional

    def applied_weight(self, loss_name: str, *, epoch: int, iteration: int) -> float:
        return resolve_loss_weight(
            self.weight_table, loss_name, scheduled=self.scheduled_weights, iteration=iteration
        )

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor | None,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        if target is None:
            if losses_dict and not self._target_is_optional:
                raise ValueError(
                    f"the declared losses {sorted(losses_dict)} grade a (prediction, target) "
                    "pair, and this step has no target"
                )
            return LossOutput(total=torch.zeros((), device=pred.device), components={})
        components: dict[str, torch.Tensor] = {}
        total = fold_builder_image_losses(
            losses_dict,
            self.weight_table,
            self.scheduled_weights,
            pred,
            target,
            components,
            inline_managed=frozenset(),  # the engine is given the losses without them
            iteration=iteration,
        )
        if total is None:
            total = torch.zeros((), device=pred.device)
        return LossOutput(total=total, components=components)


class SourceRoleLosses(FoldedImageLosses):
    """The declared ``role: source`` losses of an unpaired strategy, on (translation, source)."""

    def __init__(self, strategy: Any) -> None:
        super().__init__(strategy._weight_table, scheduled_overrides(strategy))
        self._strategy = strategy

    def compute(self, pred: torch.Tensor, target: Any, **kwargs: Any) -> LossOutput:
        total, components = unpaired_source_terms(self._strategy, pred, target)
        if total is None:
            total = torch.zeros((), device=pred.device)
        return LossOutput(total=total, components=components)


class ObjectiveComputer(FoldedImageLosses):
    """``objective`` as the step's loss computer, beside the strategy's own weight table.

    For an objective that is not a weighted sum over the declared losses. Its ``compute`` is
    ``objective``; a term with a ``weight_key`` still resolves its weight as in any other step.
    """

    def __init__(self, strategy: Any, objective: Callable[..., LossOutput]) -> None:
        super().__init__(strategy._weight_table, scheduled_overrides(strategy))
        self._objective = objective

    def compute(self, pred: torch.Tensor, target: Any, **kwargs: Any) -> LossOutput:
        return self._objective(pred=pred, target=target, **kwargs)


class NamedTotal:
    """``computer`` whose total, multiplied by ``scale``, is also logged as the column ``name``."""

    def __init__(self, computer: DeclaredLossComputer, name: str, scale: float = 1.0) -> None:
        self._computer = computer
        self._name = name
        self._scale = scale
        self.weight_table = computer.weight_table
        self.scheduled_weights = computer.scheduled_weights
        self.applied_weight = computer.applied_weight

    def compute(self, pred: torch.Tensor, target: Any, **kwargs: Any) -> LossOutput:
        out = self._computer.compute(pred=pred, target=target, **kwargs)
        total = out.total * self._scale
        return LossOutput(total=total, components={**out.components, self._name: total.detach()})


def declared_losses(strategy: Any) -> dict[str, Any]:
    """The losses the builder made from ``losses:``, by name; empty without an environment."""
    return dict(getattr(strategy.env, "losses", None) or {})


def own_loss_computer(
    strategy: Any, terms: tuple[LossTerm, ...]
) -> tuple[DeclaredLossComputer, dict[str, Any]]:
    """A ``_step_computer`` that runs the declared losses through ``strategy.loss_computer``.

    The ones the strategy requires are its own terms, so the computer never sees them.
    """
    own = required_losses_for(type(strategy), strategy.config)
    declared = declared_losses(strategy)
    return strategy.loss_computer, {
        name: loss for name, loss in declared.items() if canonical_loss_name(name) not in own
    }


def source_role_computer(
    strategy: Any, terms: tuple[LossTerm, ...]
) -> tuple[DeclaredLossComputer, dict[str, Any]]:
    """A ``_step_computer`` for an unpaired step: ``role: source`` losses lock structure to the input."""
    return SourceRoleLosses(strategy), {}


def mapping_batch(strategy: Any, step: TrainingStepInput) -> Mapping[str, Any]:
    """The step's batch, a dict or ``TrainingBatch``; raises for a bare tensor."""
    batch = strategy._resolve_legacy_batch(step.input_batch, step.extras)
    if batch is None or not hasattr(batch, "get"):
        raise ValueError(
            f"{type(strategy).__name__} requires a mapping batch (dict/TrainingBatch); "
            f"got {type(batch)!r}."
        )
    return batch


class _StrategyParts:
    """The strategy's three part methods under the names the engine calls."""

    def __init__(self, strategy: InlineObjectiveMixin) -> None:
        self._strategy = strategy

    def prepare(self, step: TrainingStepInput) -> PreparedInputs:
        return self._strategy._step_inputs(step)

    def predict(self, prepared: PreparedInputs) -> Prediction:
        return self._strategy._step_prediction(prepared)

    def adapt(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return self._strategy._step_pair(step, prepared, prediction)


class InlineObjectiveMixin:
    """A strategy that computes its own objective on its own forward.

    It overrides ``_step_inputs`` when the model is not fed the prepared pair, ``_own_terms``
    when its objective is not the plain L1, and ``_step_prediction`` when the forward returns
    more than the graded prediction. ``folds_image_losses`` decides whether the other declared image losses are
    folded onto the graded pair, so the declaration the audit reads is the behaviour. A
    strategy whose declared losses run through its own loss computer overrides ``_step_computer``.
    """

    env: Any
    _weight_table: Any
    _live_loss_weight: Callable[..., float]

    #: A batch may lack the supervised target; the declared image losses then grade nothing.
    target_is_optional: ClassVar[bool] = False
    #: The column that also carries the total of the folded losses, when that total has a name.
    folded_total_column: ClassVar[str | None] = None

    _compute_losses_impl = compute_step_losses

    def _plan_step(self, step: TrainingStepInput) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        return step, self._own_terms()

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The losses the strategy computes itself: by default the L1 at its table weight."""
        return (Term("loss_l1", graded_loss("l1"), "l1"),)

    def _live(self, *terms: Term) -> tuple[LossTerm, ...]:
        """The table-weighed ``terms`` whose weight is above 0 now: the others cost nothing."""
        return tuple(t for t in terms if self._live_loss_weight(t.weight_key) > 0)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """What the model is called with; ``batch_context["target"]`` is what it is graded on.

        By default the pair ``train_step`` prepared.
        """
        return PreparedInputs(step.input_batch, batch_context={"target": step.target_batch})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        return Prediction(self.env.generator(prepared.model_input, **prepared.forward_kwargs))

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        return LossInputs(pred=prediction.output, target=prepared.batch_context.get("target"))

    def _step_computer(
        self, terms: tuple[LossTerm, ...]
    ) -> tuple[DeclaredLossComputer, dict[str, Any]]:
        """What applies the declared losses, and the ones it applies: by default the image fold."""
        cls = type(self)
        declared: dict[str, Any] = {}
        if declared_folds_image_losses(cls):
            _refuse_double_count(cls, terms)
            declared = drop_inline(declared_losses(self), cls)
        fold = FoldedImageLosses(
            self._weight_table,
            scheduled_overrides(self),
            target_is_optional=self.target_is_optional,
        )
        if self.folded_total_column is not None:
            return NamedTotal(fold, self.folded_total_column), declared
        return fold, declared

    def _step_reporters(self) -> tuple[StepReporter, ...]:
        """Columns that are not a loss, such as a host number no tensor holds."""
        return ()

    def _step_engine(self, terms: tuple[LossTerm, ...] = ()) -> StepEngine:
        computer, declared = self._step_computer(terms)
        parts = _StrategyParts(self)
        return StepEngine(
            preparer=parts,
            predictor=parts,
            loss_inputs=parts,
            computer=computer,
            declared_losses=declared,
            terms=terms,
            reporters=self._step_reporters(),
            computes_held_terms=True,  # nothing else may carry the gradient during a warm-up
        )


def _refuse_double_count(cls: type, terms: Sequence[LossTerm]) -> None:
    """Raise when a term's table entry would also be folded from the declared losses."""
    keys = {canonical_loss_name(term.weight_key) for term in terms if term.weight_key}
    if twice := sorted(keys - fold_skip_set(cls)):
        raise ValueError(
            f"{cls.__name__} computes {twice} itself but does not list them in inline_losses, "
            "so the fold would add them a second time."
        )
