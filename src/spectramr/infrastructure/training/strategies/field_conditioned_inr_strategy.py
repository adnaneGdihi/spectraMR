"""Field-conditioned INR super-resolution (MICCAI MRIxFields2026, B-2.8).

Trains a :class:`FieldConditionedINR` (SIREN coordinate-MLP) to render the high-field
target from the ULF source image conditioned on the continuous target field. The INR
is resolution-free; the field FiLM-modulates the render so the same anatomy maps to the
requested field. ``use_field_conditioning=False`` passes a constant (zero) field — the
one-knob ablation isolating the value of conditioning.

The objective is the L1 of that render against the target.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .reconstruction import ReconstructionTrainingStrategy


def _render(
    model: Any,
    x: torch.Tensor,
    b_t: torch.Tensor,
    use_field_conditioning: bool,
    contrast_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Render the target image; field-agnostic (zero field) when conditioning off."""
    fs = b_t.reshape(-1).float()
    if not use_field_conditioning:
        fs = torch.zeros_like(fs)
    return model(x, field_strength=fs, contrast_id=contrast_id)


class FieldConditionedINRStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a field-conditioned SIREN INR for cross-field SR (B-2.8)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_conditioned_inr", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "field_conditioned_inr", None)
        self._inr_use_field = (
            bool(getattr(cfg, "use_field_conditioning", True)) if cfg is not None else True
        )
        lambda_l1 = self._declared_inline_l1_weight()
        if getattr(self, "logging_service", None):
            self.logging_service.log_info(
                f"FieldConditionedINRStrategy: use_field_conditioning="
                f"{self._inr_use_field} lambda_l1={lambda_l1}"
            )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        return PreparedInputs(
            model_input=batch["input"],
            forward_kwargs={
                "b_t": batch["field_strength_target"],
                "use_field_conditioning": self._inr_use_field,
                "contrast_id": batch.get("contrast_id"),
            },
            batch_context={"target": batch["target"]},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        return Prediction(
            output=_render(self.env.generator, prepared.model_input, **prepared.forward_kwargs)
        )

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength_target: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample target field + contrast id into batch_context (the gated
        seam only forwards fields the signature declares)."""
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = render the target image at the validation sample's field."""
        x0 = batch_context.get("input", input_batch)
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None:
            raise ValueError(
                "FieldConditionedINRStrategy validation requires per-sample "
                "'field_strength_target' (set data.expose_field_strength_target on the "
                "mrixfields dataset). Got field_strength_target=None."
            )
        b_t = b_t if torch.is_tensor(b_t) else torch.as_tensor(b_t, device=x0.device)
        return _render(
            self.env.generator,
            x0,
            b_t,
            getattr(self, "_inr_use_field", True),
            batch_context.get("contrast_id", kwargs.get("contrast_id")),
        )
