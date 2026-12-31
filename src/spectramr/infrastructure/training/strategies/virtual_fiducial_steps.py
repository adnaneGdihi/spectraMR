"""Step bodies of :class:`ConcreteVirtualFiducialStrategy`.

The class assigns these functions as its engine hooks, so each takes the strategy as ``self``.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.column_report import ColumnsReport
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    FoldedImageLosses,
)
from spectramr.infrastructure.training.strategies.engine.protocols import StepReporter
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.loss_folding import scheduled_overrides
from spectramr.infrastructure.training.strategies.simulator_builder import twin_image_target
from spectramr.models.losses.computers.base import LossOutput


class DomainLosses(FoldedImageLosses):
    """The declared losses, each on the tensor domain it was listed under."""

    def __init__(self, strategy: Any) -> None:
        super().__init__(strategy._weight_table, scheduled_overrides(strategy))
        self._strategy = strategy

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        strategy = self._strategy
        total, components = strategy._apply_domain_losses(
            strategy._weighted_loss_specs(), pred, target, strategy.device, **kwargs
        )
        return LossOutput(total=total, components=components)


def step_inputs(self: Any, step: TrainingStepInput) -> PreparedInputs:
    """Corrupt the clean target with the twin; validation hands over the pass it scores."""
    rec = step.extras.get("reconstruction")
    if rec is None:
        rec = self._reconstruct(twin_image_target(self.config, step.target_batch), None, step.batch)
    # Marker-mechanism visibility snapshot (pitfall #16 facade guard).
    # The base "first_steps" auto-snapshot captures the PRE-twin input — so
    # input_raw == input_prepared == target and the markers are invisible.
    # Snapshot the simulator's OUTPUTS so the mechanism is verifiable.
    self._snapshot_twin_outputs(
        step=int(step.extras.get("iteration", 0) or 0),
        epoch=step.epoch,
        clean_norm=rec.clean_norm,
        corrupted_norm=rec.corrupted_norm,
        marker_residual=rec.marker_residual,
        marker_prior_norm=rec.marker_prior,
    )
    return PreparedInputs(rec.corrupted_norm, batch_context={"rec": rec, "target": rec.clean_norm})


def step_prediction(self: Any, prepared: PreparedInputs) -> Prediction:
    """The network ran inside ``_reconstruct``."""
    return Prediction(prepared.batch_context["rec"].pred)


def step_pair(
    self: Any, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
) -> LossInputs:
    """The complex pair, with what the deformation and marker losses read."""
    # A field-deforming generator (neural_advection) caches its STN velocity
    # field; route it as an intermediate so the hyperelastic-Jacobian loss
    # regularises the DEFORMATION FIELD, not the reconstructed image.
    deform = getattr(unwrap_model(self.generator_model), "last_deformation_field", None)
    return LossInputs(
        pred=prediction.output,
        target=prepared.batch_context["target"],
        kwargs={
            "intermediate_outputs": [deform] if deform is not None else None,
            "marker_inputs": {
                "marker_mask": self.simulator.marker_mask.to(self.device),
                "marker_prior": prepared.batch_context["rec"].marker_prior,
            },
        },
    )


def step_computer(self: Any, terms: tuple[LossTerm, ...]) -> tuple[DomainLosses, dict[str, Any]]:
    """The declared losses are bound and applied by the strategy's own domain router."""
    return DomainLosses(self), {}


def own_terms(self: Any) -> tuple[LossTerm, ...]:
    """Marker anchoring; ``MarkerCorruptionLoss`` receives native complex64."""

    def marker(ctx: StepContext) -> torch.Tensor:
        return self.loss_marker(
            ctx.prediction.output,
            ctx.target,
            marker_mask=self.simulator.marker_mask.to(self.device),
            ideal_marker=ctx.prepared.batch_context["rec"].marker_prior,
        )

    weight = self._live_or_static_weight("marker_corruption", self._lambda_marker)
    return (Term("loss_marker", marker, weight),)


def step_reporters(self: Any) -> tuple[StepReporter, ...]:
    """The ``train_*`` metrics; validation reuses the step in eval mode and scores its own."""

    def train_metrics(ctx: StepContext) -> dict[str, float]:
        if not self.generator_model.training:
            return {}
        return self._train_metrics(ctx.prediction.output, ctx.target)

    return (ColumnsReport(train_metrics),)
