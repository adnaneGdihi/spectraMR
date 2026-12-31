"""Encode-once / render-anywhere cross-field translation (MICCAI MRIxFields2026).

Realises arms B-3.8 (any-to-any, Task 3) and B-1.9 (fixed target → 7T, Task 1) on
the :class:`AnatomyFieldRenderer` backbone: L1 on the rendered image plus an optional
latent-cycle identifiability term.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term, ValueTerm, graded_loss


class CrossFieldTranslationStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train AnatomyFieldRenderer for cross-field translation (B-3.8 / B-1.9)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="cross_field_translation", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1", "latent_cycle"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        # cross_field_translation reuses reconstruction plumbing; verify the mode
        # explicitly (the parent only accepts reconstruction-family modes).
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "cross_field", None)
        if cfg is None:
            raise ValueError(
                "cross_field_translation needs a training.cross_field block that declares "
                "lambda_latent_cycle (0 disables the latent-cycle term); it has no default."
            )
        self._declared_inline_l1_weight()  # raises when losses.image_losses declares no l1
        self._lambda_cycle = float(cfg.lambda_latent_cycle)
        # contrast_conditioning knob (#15): gate the FiLM contrast id end-to-end so
        # the toggle is real (was advertised-but-unread). Stamped below for provenance.
        self._contrast_conditioning = bool(cfg.contrast_conditioning)
        if getattr(self, "logging_service", None):
            self.logging_service.log_info(
                f"CrossFieldTranslationStrategy: lambda_latent_cycle="
                f"{self._lambda_cycle} contrast_conditioning="
                f"{self._contrast_conditioning}"
            )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        lam = self._lambda_cycle
        cycle: LossTerm = (
            Term("loss_latent_cycle", self._latent_cycle_loss, lam)
            if lam > 0.0
            else ValueTerm("loss_latent_cycle", self._latent_cycle_loss, 0.0)  # logged as 0
        )
        return (Term("loss_recon", graded_loss("l1"), "l1"), cycle)

    def _latent_cycle_loss(self, ctx: StepContext) -> torch.Tensor:
        """``||E(R(q, b_t), b_t) - q||_1``: the rendered image sits at the target field."""
        q_re = self.env.generator.encode(ctx.graded.pred, ctx.prepared.forward_kwargs["b_t"])
        return shared_loss("l1")(q_re, ctx.prediction.intermediates[0])

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        contrast = self._contrast_conditioning
        return PreparedInputs(
            model_input=batch["input"],
            forward_kwargs={
                "b_s": batch["field_strength"],
                "b_t": batch["field_strength_target"],
                "cid": batch.get("contrast_id") if contrast else None,
            },
            batch_context={"target": batch["target"]},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        generator = self.env.generator
        kwargs = prepared.forward_kwargs
        q = generator.encode(prepared.model_input, kwargs["b_s"])
        x_hat = generator.render(q, kwargs["b_t"], kwargs["cid"])
        return Prediction(output=x_hat, intermediates=[q])

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength: Any = None,
        field_strength_target: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample source/target fields + contrast into ``batch_context``.

        Declaring these makes the pipeline's gated validation seam forward them so
        :meth:`_validation_forward` can render at the validation sample's own target
        field (AnatomyFieldRenderer.forward requires ``field_strength``).
        """
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation prediction = render at the target field.

        The inherited reconstruction default calls ``generator(x)`` without
        ``field_strength``, which AnatomyFieldRenderer rejects; here we encode then
        render at the validation sample's target field (pitfall #18: the metric
        scores the actually-translated image).
        """
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None or b_s is None:
            raise ValueError(
                "CrossFieldTranslationStrategy validation requires per-sample "
                "'field_strength' (source) and 'field_strength_target'. Set "
                "data.expose_field_strength_target on the mrixfields dataset. Got "
                f"field_strength={b_s!r}, field_strength_target={b_t!r}."
            )
        cid = (
            batch_context.get("contrast_id", kwargs.get("contrast_id"))
            if getattr(self, "_contrast_conditioning", True)
            else None
        )
        gen = self.env.generator
        b_s = torch.as_tensor(b_s, device=x0.device).reshape(-1).float()
        return gen.render(gen.encode(x0, b_s), b_t, cid)
