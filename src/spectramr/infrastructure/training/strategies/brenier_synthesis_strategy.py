"""Source-conditioned Brenier OT-map synthesis training (MICCAI MRIxFields2026, B-1.5).

Trains a :class:`~spectramr.models.generators.brenier_icnn.BrenierICNN` (a source-field-
conditioned input-convex potential whose gradient is the Brenier optimal-transport map) to
synthesise the 7T target from the source via L1. The convexity (Brenier guarantee) is
structural on the model, so the one-knob ablation (``model_kwargs.enforce_convexity``) lives
there. Conditions on the SOURCE field (varies on Task 1 -> genuinely load-bearing).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .reconstruction import ReconstructionTrainingStrategy


class BrenierSynthesisStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a source-conditioned Brenier OT map to 7T (B-1.5)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="brenier_synthesis", workflows=None
    )

    #: Loss ownership (mrixfields review 2026-09-03): computes its objective inline and folds NOTHING else: any other declared image loss is a decoy.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = False

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        self._declared_inline_l1_weight()  # raises when losses.image_losses declares no l1

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        return PreparedInputs(
            model_input=batch["input"],
            forward_kwargs={
                # The SOURCE field conditions the potential psi_b.
                "field_strength": batch["field_strength"].reshape(-1).float(),
                "contrast_id": batch.get("contrast_id"),
            },
            batch_context={"target": batch["target"]},
        )

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample SOURCE field + contrast id into batch_context (gated seam)."""
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = apply the Brenier map to the source at its source field; clamp [0,1]."""
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        if b_s is None:
            raise ValueError(
                "BrenierSynthesisStrategy validation requires per-sample 'field_strength' "
                "(the source field). Got None."
            )
        b_s = torch.as_tensor(b_s, device=x0.device).reshape(-1).float()
        return self.env.generator(
            x0,
            field_strength=b_s,
            contrast_id=batch_context.get("contrast_id", kwargs.get("contrast_id")),
        ).clamp(0.0, 1.0)
