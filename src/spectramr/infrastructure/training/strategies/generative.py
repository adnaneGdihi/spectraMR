"""Generative (likelihood-based) training strategy.

Added 2026-05-22 for the Phase-3 normalising-flow models (``glow``,
``equivariant_flow``) re-implemented from the deletion ledger
(TODO/deleted_model_types_reimplementation_plan.md). Those models declare
``training_mode="generative"`` and are trained by maximum likelihood, a
paradigm the framework previously lacked.

The strategy is deliberately model-agnostic: it asks the model for a
likelihood in priority order
  1. ``model.log_prob(x)``        — exact-likelihood flows (Glow, equivariant)
  2. ``model.training_loss(x)``   — models that expose their own objective
  3. ``model(x) -> (z, log_det)`` — generic flow contract; standard-normal NLL
and raises if none of those are available: there is no default to an unrelated
objective (CLAUDE.md pitfall #9).
"""

from __future__ import annotations

import logging
import math
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.elementary import shared_loss

from .base import BaseTrainingStrategy
from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, ObjectiveComputer

logger = logging.getLogger(__name__)

_NLL_METRIC = "nll_bits_per_dim"


def _model_objective(
    pred: torch.Tensor, column: str, value: torch.Tensor, **_: Any
) -> LossOutput:
    """The objective is already in the prediction; ``column`` logs ``value`` beside it."""
    return LossOutput(total=pred, components={column: value})


class GenerativeTrainingStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Maximum-likelihood training for generative density models."""

    capabilities = StrategyCapabilities(
        paradigm="generative",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It fits a density and scores a likelihood; it has no reconstruction to write."
    )

    #: The objective is the model's own likelihood (or ``training_loss``); no declared loss
    #: is inline and none is folded.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False

    def __init__(self, env: Any = None, device: Any = None, **kwargs: Any) -> None:
        super().__init__(env=env, device=device, **kwargs)
        self._verify_strategy_config()

    @staticmethod
    def _standard_normal_log_prob(z: torch.Tensor, log_det: torch.Tensor) -> torch.Tensor:
        """Per-sample ``log p(x) = log N(z; 0, I) + log|det J|`` in nats ``[B]``."""
        z_flat = z.reshape(z.shape[0], -1)
        d = z_flat.shape[1]
        log_pz = -0.5 * (z_flat**2).sum(dim=1) - 0.5 * d * math.log(2 * math.pi)
        return log_pz + log_det.reshape(z.shape[0])

    @staticmethod
    def _likelihood_terms(likelihood: Any, num_dims: int) -> dict[str, torch.Tensor]:
        """The objective in nats and the registered bits-per-dimension it is logged as."""
        bpd = shared_loss("nll_bits_per_dim")(likelihood, num_dims=num_dims)
        return {"g_total_loss": bpd * (num_dims * math.log(2.0)), "loss_nll": bpd}

    @staticmethod
    def _density_input(input_batch: Any, target_batch: Any) -> torch.Tensor:
        """The tensor whose density is modelled; training and validation share it."""
        if target_batch is None:
            raise ValueError("GenerativeTrainingStrategy models the density of the batch target; it carries none.")
        return target_batch

    @staticmethod
    def _per_sample_log_prob(
        model: Any, x: torch.Tensor, condition: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Per-sample ``log p(x)`` in nats ``[B]`` from ``log_prob`` or ``(z, log_det)``."""
        log_prob = getattr(model, "log_prob", None)
        if callable(log_prob):
            if getattr(model, "conditions_on_input", False):
                # Same conditional density training scores: p(target | input).
                if condition is None:
                    raise ValueError(f"{type(model).__name__} conditions on the input batch.")
                return log_prob(x, condition=condition).reshape(x.shape[0])
            return log_prob(x).reshape(x.shape[0])
        out = model(x)
        if isinstance(out, tuple) and len(out) == 2:
            return GenerativeTrainingStrategy._standard_normal_log_prob(*out)
        raise TypeError(
            f"GenerativeTrainingStrategy validation needs an exact likelihood, but "
            f"{type(model).__name__} exposes neither log_prob(x) nor a (z, log_det) forward."
        )

    @torch.no_grad()
    def validation_step(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, float]:
        """Score the model's own likelihood: ``val_loss`` (nats) and ``nll_bits_per_dim``.

        The registered ``nll_bits_per_dim`` metric reads ``preds`` as a per-element
        NLL in nats, so it receives ``-log p(x) / D`` broadcast over each sample's
        elements (the mean is unchanged). The flow latent ``z`` is never scored.
        """
        del kwargs  # batch_idx from the loop; the likelihood needs no context
        computer = self.validation_metrics_computer
        requested = computer.get_metric_names()
        unsupported = sorted(set(requested) - {_NLL_METRIC})
        if unsupported:
            raise ValueError(
                f"GenerativeTrainingStrategy scores a density, not an image: "
                f"validation.scoring.compute names {unsupported}, which need a pixel "
                f"prediction. Use {_NLL_METRIC!r}."
            )
        model = self.generator_model
        x = self._density_input(input_batch, target_batch).to(self.device, non_blocking=True)
        was_training = model.training
        model.eval()
        try:
            condition = (
                None
                if input_batch is None
                else validation_prepared_input(self, input_batch.to(self.device))
            )
            log_px = self._per_sample_log_prob(model, x, condition).float()
        finally:
            model.train(was_training)
        nll = -log_px
        metrics: dict[str, Any] = {"val_loss": nll.mean()}
        if requested:
            nats_per_dim = (nll / x[0].numel()).view(-1, *([1] * (x.ndim - 1))).expand_as(x)
            metrics.update(computer.compute(nats_per_dim, x))
        return self._convert_metrics_to_floats(metrics)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        # ``extras.get`` would evaluate the default eagerly and touch ``self.env`` even
        # for a caller that supplied ``model=``.
        model = step.extras["model"] if "model" in step.extras else self.generator_model  # noqa: SIM401
        x = self._density_input(step.input_batch, step.target_batch)
        has_likelihood = callable(getattr(model, "log_prob", None))
        has_objective = callable(getattr(model, "training_loss", None))
        column = "loss_objective" if has_objective and not has_likelihood else "loss_nll"
        context = {"model": model, "condition": step.input_batch, "column": column}
        return PreparedInputs(x, batch_context=context)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        context = prepared.batch_context
        terms = self._objective_terms(context["model"], prepared.model_input, context["condition"])
        return Prediction(terms["g_total_loss"], intermediates=[terms[context["column"]]])

    def _objective_terms(
        self, model: Any, x: torch.Tensor, condition: torch.Tensor | None
    ) -> dict[str, torch.Tensor]:
        """The objective and its logged column, from the model's likelihood."""
        log_prob = getattr(model, "log_prob", None)
        if callable(log_prob):
            if getattr(model, "conditions_on_input", False):
                # A conditional density p(target | input): the input is its condition.
                if condition is None:
                    raise ValueError(f"{type(model).__name__} conditions on the input batch.")
                log_px = log_prob(x, condition=condition)
            else:
                log_px = log_prob(x)
            return self._likelihood_terms(log_px, x[0].numel())

        training_loss = getattr(model, "training_loss", None)
        if callable(training_loss):
            loss = training_loss(x)
            return {"g_total_loss": loss, "loss_objective": loss}

        out = model(x)
        if isinstance(out, tuple) and len(out) == 2:
            z, log_det = out
            return self._likelihood_terms((z, log_det), z[0].numel())

        raise TypeError(
            f"GenerativeTrainingStrategy trains a likelihood, but {type(model).__name__} "
            "exposes neither log_prob(x), training_loss(x) nor a (z, log_det) forward."
        )

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        (value,) = prediction.intermediates
        kwargs = {"column": prepared.batch_context["column"], "value": value}
        return LossInputs(prediction.output, None, kwargs=kwargs)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return ()

    def _step_computer(self, terms: tuple[LossTerm, ...]) -> tuple[Any, dict[str, Any]]:
        return ObjectiveComputer(self, _model_objective), {}
