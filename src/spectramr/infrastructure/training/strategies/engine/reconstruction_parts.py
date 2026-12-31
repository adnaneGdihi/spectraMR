"""The parts of the supervised reconstruction step, each holding only the calls it makes."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from torch import nn

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.generator_artifact_hooks import (
    collect_auxiliary_losses,
)
from spectramr.infrastructure.training.strategies.tall_locality import (
    TALL_LOCALITY_LOSS_KEY,
    arm_tall_locality,
    tall_locality_term,
)
from spectramr.infrastructure.training.strategies.unit_gain_seam import change_forward_context

from .parts import LossInputs, Prediction, PreparedInputs, StepContext

Forward = Callable[
    [torch.Tensor, dict[str, Any], dict[str, Any]],
    tuple[torch.Tensor, list[torch.Tensor] | None],
]
Pair = tuple[torch.Tensor, torch.Tensor]


class BatchInputs:
    """Batch context first, then the generator's input and kwargs built from it."""

    def __init__(
        self,
        context: Callable[..., dict[str, Any]],
        inputs: Callable[[dict[str, Any], torch.Tensor], tuple[torch.Tensor, dict[str, Any]]],
    ) -> None:
        self._context = context
        self._inputs = inputs

    def prepare(self, step: TrainingStepInput) -> PreparedInputs:
        context = self._context(step.input_batch, step.target_batch, **step.extras)
        model_input, forward_kwargs = self._inputs(context, step.input_batch)
        return PreparedInputs(
            model_input=model_input, forward_kwargs=forward_kwargs, batch_context=context
        )


class LocalityForward:
    """The generator forward, with its auxiliary and TALL locality terms."""

    def __init__(
        self, forward: Forward, generator: Callable[[], nn.Module], locality_weight: float
    ) -> None:
        self._forward = forward
        self._generator = generator
        self._weight = locality_weight

    def predict(self, prepared: PreparedInputs) -> Prediction:
        arm_tall_locality(self._generator(), self._weight)
        output, intermediates = self._forward(
            prepared.model_input,
            cast("dict[str, Any]", prepared.forward_kwargs),
            cast("dict[str, Any]", prepared.batch_context),
        )
        # Read both now: any later generator call overwrites them.
        auxiliary = collect_auxiliary_losses(self._generator())
        locality = tall_locality_term(self._generator(), self._weight)
        if locality is not None:
            auxiliary = {TALL_LOCALITY_LOSS_KEY: locality, **auxiliary}
        return Prediction(output=output, intermediates=intermediates, auxiliary=auxiliary)


class PinnResidual:
    """The unweighted PDE residual of a prediction; a failing module raises."""

    def __init__(self, module: nn.Module, logging_service: Any) -> None:
        self._module = module
        self._log = logging_service

    def __call__(self, prediction: torch.Tensor, context: Mapping[str, Any]) -> torch.Tensor:
        try:
            residual = self._module(prediction, context)
            # ``.item()`` is a GPU sync, so it stays behind the DEBUG level check.
            if (
                isinstance(residual, torch.Tensor)
                and residual.requires_grad
                and self._log
                and self._log.logger.isEnabledFor(logging.DEBUG)
            ):
                self._log.log_debug(f"PINN loss computed: {residual.item():.6f}")
        except Exception as e:
            if self._log:
                self._log.log_warning(f"PINN loss computation failed: {e!s}")
            raise
        return residual


class ReconstructionLossInputs:
    """PINN on the raw prediction, the loss kwargs, the change forward, then the graded pair."""

    def __init__(
        self,
        *,
        split: Callable[..., tuple[torch.Tensor, dict[str, Any]]],
        declared: Mapping[str, Any],
        model_config: Any,
        forward: Forward,
        graded_pair: Callable[[torch.Tensor, torch.Tensor, Any], Pair],
        pinn: PinnResidual | None,
    ) -> None:
        self._split = split
        self._declared = dict(declared)
        self._model_config = model_config
        self._forward = forward
        self._graded_pair = graded_pair
        self._pinn = pinn

    def adapt(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        context = cast("dict[str, Any]", prepared.batch_context)
        forward_kwargs = cast("dict[str, Any]", prepared.forward_kwargs)
        residual = None if self._pinn is None else self._pinn(prediction.output, context)
        target = context["hr"]
        pred, loss_context = self._split(prediction.output, target, context)
        loss_context.update(
            change_forward_context(
                self._declared,
                self._model_config,
                prepared.model_input,
                lambda x: self._forward(x, forward_kwargs, context)[0],
            )
        )
        # The metrics apply the scoring transform themselves, so they get the ungraded one.
        metrics_pred = pred
        pred, target = self._graded_pair(pred, target, step.batch)
        return LossInputs(
            pred=pred,
            target=target,
            kwargs={
                "pinn_loss": residual,
                "intermediate_outputs": prediction.intermediates,
                **loss_context,
            },
            metrics_pred=metrics_pred,
        )


class EpistemicVarianceReporter:
    """``nig_epistemic_var`` = beta / (nu (alpha - 1)) of an evidential head, on device."""

    def report(self, ctx: StepContext) -> Mapping[str, torch.Tensor]:
        params = ctx.graded.kwargs.get("nig_params")
        if params is None:
            return {}
        nu, alpha, beta = params[:, 1:2], params[:, 2:3], params[:, 3:4]
        variance = beta / (nu * (alpha - 1.0)).clamp(min=1e-6)
        return {"nig_epistemic_var": variance.mean().detach()}


class TrainingMetricsReporter:
    """``train_*`` monitoring metrics against the step's target batch."""

    def __init__(
        self, score: Callable[..., Mapping[str, Any]], config: Any, device: torch.device
    ) -> None:
        self._score = score
        self._config = config
        self._device = device

    def report(self, ctx: StepContext) -> Mapping[str, torch.Tensor]:
        # ``iteration`` is the live loop one, so ``train_metric_interval`` throttles.
        scores = self._score(
            pred=ctx.graded.metrics_pred,
            target=ctx.step.target_batch,
            config=self._config,
            current_step=ctx.step.iteration,
            batch_data=ctx.step.batch,
        )
        return {k: torch.tensor(v, device=self._device) for k, v in scores.items()}
