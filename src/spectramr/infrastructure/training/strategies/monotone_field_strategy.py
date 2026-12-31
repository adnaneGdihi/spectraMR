"""Monotone field-ordered generator training (MICCAI MRIxFields2026, B-2.6).

Trains a :class:`MonotoneFieldOrderedGenerator` to render the target image at its field
via an L1 reconstruction loss, with an optional soft monotonicity penalty. The
field-monotonicity itself is STRUCTURAL (the model's softplus cumulative-residual head),
so the one-knob ablation lives on the model (``model_kwargs.enforce_monotone``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term, graded_loss
from .reconstruction import ReconstructionTrainingStrategy


class MonotoneFieldStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train the monotone field-ordered generator (B-2.6)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="monotone_field", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "monotone_field", None)
        self._declared_inline_l1_weight()  # raises when losses.image_losses declares no l1
        self._mf_lambda_monotone = (
            float(getattr(cfg, "lambda_monotone", 0.0)) if cfg is not None else 0.0
        )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        own: list[LossTerm] = [Term("loss_l1", graded_loss("l1"), "l1")]
        if self._mf_lambda_monotone > 0.0:
            own.append(Term("loss_monotone", self._monotone_loss, self._mf_lambda_monotone))
        return tuple(own)

    @staticmethod
    def _monotone_loss(ctx: StepContext) -> torch.Tensor:
        """Penalise field inversion: rendering at a higher field must not be smaller.

        Belt-and-suspenders; the softplus head already guarantees it structurally.
        """
        return shared_loss("one_sided_hinge")(ctx.graded.pred, ctx.prediction.intermediates[0])

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        b_t = batch["field_strength_target"].reshape(-1).float()
        return PreparedInputs(
            model_input=batch["input"],
            forward_kwargs={"field_strength": b_t},
            batch_context={"target": batch["target"]},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        model: Any = self.env.generator
        pred = model(prepared.model_input, **prepared.forward_kwargs)
        if self._mf_lambda_monotone <= 0.0:
            return Prediction(pred)
        # b_hi is capped at the model's trained field range (10**tau_max), so the probe
        # stays inside the bases' support for any field range.
        anchors = getattr(model, "anchors", None)
        ceiling = 10.0 ** float(anchors.max()) if anchors is not None else 7.0
        b_hi = (prepared.forward_kwargs["field_strength"] * 1.5).clamp_max(ceiling)
        pred_hi = model(prepared.model_input, field_strength=b_hi)
        return Prediction(output=pred, intermediates=[pred_hi])

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength_target: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample target field into batch_context (gated seam)."""
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = render the target image at the validation sample's field."""
        x0 = batch_context.get("input", input_batch)
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None:
            raise ValueError(
                "MonotoneFieldStrategy validation requires per-sample "
                "'field_strength_target' (set data.expose_field_strength_target on the "
                "mrixfields dataset). Got field_strength_target=None."
            )
        # Move to the input device unconditionally (an already-tensor CPU field would
        # otherwise crash a CUDA model; the generator's anchors are device-safe too).
        b_t = torch.as_tensor(b_t, device=x0.device).reshape(-1).float()
        return self.env.generator(x0, field_strength=b_t)
