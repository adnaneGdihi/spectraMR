"""Steerable C_4-equivariant cross-field synthesis training (MICCAI MRIxFields2026, B-1.4).

Trains a :class:`~spectramr.models.generators.steerable_field_unet.SteerableFieldUNet` to
synthesise the target image from the source via an L1 reconstruction loss, conditioned on
the SOURCE field strength. The rotation-equivariance is STRUCTURAL on the model (built from
the P4 block family), so the one-knob ablation (``model_kwargs.use_equivariance``) lives on
the model — flipping it to a matched-width plain-conv backbone isolates the equivariance
constraint (and its ``sqrt(|G|)`` generalisation benefit).

Conditioning on the SOURCE field (not the target): on Task 1 (any -> 7T) the target is fixed
at 7T, so a target-field FiLM would be inert; the source field varies per sample, so it is
genuinely load-bearing (avoids the fixed-target inert-knob trap).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .reconstruction import ReconstructionTrainingStrategy


class SteerableSynthesisStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a steerable C_4-equivariant cross-field synthesiser (B-1.4)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="steerable_synthesis", workflows=None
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
                # The SOURCE field: the target is fixed on Task 1, so only this one varies.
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
        """Validation = synthesise the target from the source at the source field."""
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        if b_s is None:
            raise ValueError(
                "SteerableSynthesisStrategy validation requires per-sample 'field_strength' "
                "(the source field; set on the mrixfields dataset). Got field_strength=None."
            )
        b_s = torch.as_tensor(b_s, device=x0.device).reshape(-1).float()
        # Clamp to the [0,1] target range before metric scoring: the generator output is
        # intentionally unbounded (raw, so training gradients flow above 1), but SSIM/PSNR
        # auto-detect data_range from the [0,1] target, so grading out-of-range pixels would
        # bias the metric AND the two arms have systematically different out-of-range stats
        # (#20). Clamp is pointwise -> equivariance-preserving. Training (L1) stays unclamped.
        return self.env.generator(
            x0,
            field_strength=b_s,
            contrast_id=batch_context.get("contrast_id", kwargs.get("contrast_id")),
        ).clamp(0.0, 1.0)
