"""Training and validation for stage 2 of slice-to-volume generation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities

from .base import BaseTrainingStrategy
from .engine import LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .engine.terms import Term
from .mixins.model_validation import ModelValidationMixin


class SliceToVolumeFlowStrategy(
    InlineObjectiveMixin, ModelValidationMixin, BaseTrainingStrategy
):
    """Fits the latent flow to the target volume, conditioned on slices of the input volume.

    The objective is the flow-matching regression in latent space, so no image
    loss enters it; validation samples whole volumes and scores them.
    """

    capabilities = StrategyCapabilities(
        paradigm="slice_to_volume_flow", lifecycle_stage=LifecycleStage.OBJECTIVE
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator takes a 3-D volume, and infer serves one slice per forward. "
        "The test pass writes the sampled volumes instead."
    )
    required_losses: ClassVar[Mapping[str, str]] = {
        "velocity_matching": "image_losses",
    }
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = False
    empty_loss_stack_is_design: ClassVar[bool] = True
    validation_forward_takes_batch_data: ClassVar[bool] = True
    #: Set after the first check: reading the loaded flag every step would sync the device.
    _autoencoder_checked: bool = False

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return (Term("loss_flow", lambda ctx: ctx.graded.pred, "velocity_matching"),)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """The model's own flow-matching loss is what the step grades."""
        model = unwrap_model(self.env.generator)
        ctx = prepared.batch_context
        return Prediction(model.flow_loss(prepared.model_input, ctx["target"], ctx["contrast"]))

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        model = unwrap_model(self.env.generator)
        if not hasattr(model, "flow_loss"):
            raise ConfigurationError(
                f"slice_to_volume_flow trains a model with flow_loss(); {type(model).__name__} has "
                "none. Set model.model_type: slice_to_volume_flow."
            )
        if not (self._autoencoder_checked or model.autoencoder_loaded):
            raise ConfigurationError(
                "the stage-1 autoencoder is not loaded; set model.warm_start.vae_checkpoint_path."
            )
        self._autoencoder_checked = True
        contrast = read_batch_field(step.batch, "contrast_idx")
        return PreparedInputs(
            step.input_batch,
            batch_context={"target": step.target_batch, "contrast": contrast},
        )

    def undersampled_input(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any]
    ) -> torch.Tensor:
        """The sparse slices, so the baseline metrics and the test guard see the measurement."""
        return unwrap_model(self.env.generator).observe(input_batch)

    def _validation_forward(
        self,
        input_batch: torch.Tensor,
        batch_context: dict[str, Any],
        batch_data: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        # Visual capture passes no batch; it puts the batch's fields in the context.
        contrast = read_batch_field(batch_data, "contrast_idx")
        if contrast is None:
            contrast = batch_context.get("contrast_idx")
        return self.env.generator(input_batch, contrast_idx=contrast)
