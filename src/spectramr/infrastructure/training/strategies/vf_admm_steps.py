"""Step bodies of :class:`ConcreteVFADMMStrategy`.

The class assigns these functions as its engine hooks, so each takes the strategy as ``self``.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.vf_operators import MarkerPriorProjection
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.column_report import ColumnsReport
from spectramr.infrastructure.training.strategies.engine import (
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.protocols import (
    DeclaredLossComputer,
    StepReporter,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.loss_folding import drop_inline
from spectramr.infrastructure.training.strategies.simulator_builder import twin_image_target
from spectramr.infrastructure.training.utils.metric_views import MetricViews
from spectramr.models.generators.vf_layout import block_to_complex


def step_inputs(self: Any, step: TrainingStepInput) -> PreparedInputs:
    """Corrupt the clean target with the twin; validation hands over the pass it scores."""
    rec = step.extras.get("reconstruction") or self._reconstruct(
        twin_image_target(self.config, step.target_batch), step.batch
    )
    clean = torch.cat([rec.clean_norm.real, rec.clean_norm.imag], dim=1)
    return PreparedInputs(rec.corrupted_input, batch_context={"rec": rec, "target": clean})


def step_prediction(self: Any, prepared: PreparedInputs) -> Prediction:
    """The network ran inside ``_reconstruct``."""
    return Prediction(prepared.batch_context["rec"].pred)


def step_pair(
    self: Any, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
) -> LossInputs:
    """The reconstruction losses grade the prediction with its marker voxels anchored."""
    prior = prepared.batch_context["rec"].marker_prior_rs
    proj_mask = self.simulator.marker_mask.to(self.device)
    if prior.shape[1] != proj_mask.shape[1]:
        proj_mask = proj_mask.expand_as(prior)
    projection = MarkerPriorProjection(marker_mask=proj_mask, marker_prior=prior).to(self.device)
    return LossInputs(pred=projection(prediction.output), target=prepared.batch_context["target"])


def step_computer(
    self: Any, terms: tuple[LossTerm, ...]
) -> tuple[DeclaredLossComputer, dict[str, Any]]:
    """The reconstruction computer, given every declared loss but the inline marker term."""
    losses: dict[str, Any] = {}
    if self.env and hasattr(self.env, "losses"):
        losses = drop_inline(self.env.losses or {}, type(self))
    return self.loss_computer, losses


def own_terms(self: Any) -> tuple[LossTerm, ...]:
    """Marker prior and anchoring on the unprojected prediction, plus the noise variance."""

    def marker_term(loss_name: str, key: str) -> Any:
        def of(ctx: StepContext) -> torch.Tensor:
            prior = ctx.prepared.batch_context["rec"].marker_prior
            return getattr(self, loss_name)(
                ctx.prediction.output,
                ctx.target,
                marker_mask=self.simulator.marker_mask.to(self.device),
                **{key: prior},
            )

        return of

    def noise_var(ctx: StepContext) -> torch.Tensor:
        corrupted = ctx.prepared.batch_context["rec"].corrupted_input
        return self.noise_estimator(corrupted, self.simulator.marker_mask.to(self.device)).mean()

    return (
        Term(
            "loss_prior",
            marker_term("loss_marker_prior", "marker_prior"),
            self._live_or_static_weight("prior", self._lambda_prior),
        ),
        Term(
            "loss_marker",
            marker_term("loss_marker", "ideal_marker"),
            self._live_or_static_weight("marker_corruption", self._lambda_marker),
        ),
        Term("noise_var", noise_var, None),
    )


def step_reporters(self: Any) -> tuple[StepReporter, ...]:
    """``train_*`` metrics on the magnitude pair ``_score`` scores (#183), training steps only."""

    def train_metrics(ctx: StepContext) -> dict[str, float]:
        step = resolve_loop_iteration(self)
        if not (self.generator_model.training and self._training_metrics_due(self.config, step)):
            return {}
        pred = block_to_complex(ctx.prediction.output.detach())
        clean = ctx.prepared.batch_context["rec"].clean_norm.detach()
        # The complex pair is kept for the phase metrics.
        return self._score_training_views(
            MetricViews(pred.abs(), clean.abs(), pred, clean if torch.is_complex(clean) else None)
        )

    return (ColumnsReport(train_metrics),)
