"""Field-conditioned spectral transfer operator training (MICCAI, B-1.6/3.7).

Trains :class:`FieldConditionedFNO` to render the target image at its field via an L1
reconstruction loss; validation renders at the validation sample's target field. The
field-conditioning mechanism (the field-token spectral multiplier) lives on the MODEL,
so the one-knob ablation is ``model_kwargs.field_token_enable``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.metrics.registry import shared_metric
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .reconstruction import ReconstructionTrainingStrategy


class FieldFNOStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a field-conditioned spectral transfer operator (B-1.6/3.7)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_fno", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if self.adapter_chains.get("pre_model"):
            # The loss reads the raw batch["input"]; a target chain is refused by the shared builder.
            raise ValueError("FieldFNOStrategy reads the raw batch; remove adapters.pre_model.")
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
        metrics = super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)
        if isinstance(metrics, dict):
            metrics.update(self._score_fno(input_batch, bc))
        return metrics

    def _score_fno(self, input_batch: Any, batch_context: dict[str, Any]) -> dict[str, float]:
        """Witness: relative output delta when the SAME input is rendered at 0.1 T vs 7 T.

        ``val_fno_field_sensitivity`` = ``mean|R(x, 7T) - R(x, 0.1T)|`` normalised by the mean
        output magnitude. The field-token spectral multiplier is zero-init = identity, so an
        INERT mechanism — the ``field_token_enable=False`` control, OR an as-yet-untrained
        multiplier — renders the two fields IDENTICALLY and the witness reads ``~0``. Once the
        multiplier trains away from identity the witness rises (``>0``), certifying *at run time*
        that the field-conditioning fired. This closes the #16 facade gap: a green smoke run on
        an untrained FNO is field-invariant *by construction*, so only this witness (not the
        smoke pass) distinguishes a live operator from the inert control. Self-gating; no new
        YAML knob (mirrors ``field_wiener_strategy._score_wiener``).
        """
        x = batch_context.get("input", input_batch)
        gen = self.env.generator
        if not isinstance(x, torch.Tensor) or x.numel() == 0 or x.dim() != 4:
            return {}
        with torch.no_grad():
            b = x.shape[0]
            hi = gen(x, field_strength=torch.full((b,), 7.0, device=x.device))
            lo = gen(x, field_strength=torch.full((b,), 0.1, device=x.device))
            change = shared_metric("symmetric_relative_output_change", hi.device)
            sensitivity = float(change(hi, lo))
        return {"val_fno_field_sensitivity": sensitivity}

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = render the target image at the validation sample's field."""
        x0 = batch_context.get("input", input_batch)
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None:
            raise ValueError(
                "FieldFNOStrategy validation requires per-sample 'field_strength_target' "
                "(set data.expose_field_strength_target). Got field_strength_target=None."
            )
        b_t = torch.as_tensor(b_t, device=x0.device).reshape(-1).float()
        return self.env.generator(x0, field_strength=b_t)
