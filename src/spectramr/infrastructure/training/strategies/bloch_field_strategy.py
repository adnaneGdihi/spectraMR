"""Bloch quantitative-parameter-bottleneck training (MICCAI, B-1.8).

Trains :class:`BlochFieldBottleneck` to render the target at its field via L1; the
field-dependent rendering (Bottomley T1 dispersion + SPGR) is structural in the model,
so the one-knob ablation (``model_kwargs.use_field_dispersion``) lives on the model.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .reconstruction import ReconstructionTrainingStrategy


class BlochFieldStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a Bloch quantitative-parameter bottleneck for cross-field render (B-1.8)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="bloch_field", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        self._declared_inline_l1_weight()  # raises when losses.image_losses declares no l1

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        b_t = batch["field_strength_target"].reshape(-1).float()
        return PreparedInputs(
            model_input=batch["input"],
            forward_kwargs={"field_strength": b_t},
            batch_context={"target": batch["target"]},
        )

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
                "BlochFieldStrategy validation requires per-sample 'field_strength_target' "
                "(set data.expose_field_strength_target). Got field_strength_target=None."
            )
        b_t = torch.as_tensor(b_t, device=x0.device).reshape(-1).float()
        return self.env.generator(x0, field_strength=b_t)
