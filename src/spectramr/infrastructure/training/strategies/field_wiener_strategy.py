"""Field-dependent spectral Wiener restoration training (MICCAI MRIxFields2026, B-2.7).

Trains a :class:`~spectramr.models.generators.field_wiener_net.FieldWienerNet` (UNet estimate +
field-conditioned empirical spectral Wiener gain) with L1. The Wiener noise level is structural on
the model, so the one-knob ablation (``model_kwargs.use_field_noise``) lives there. The headline
witness ``val_recoverable_band`` reports the recoverable frequency band, which the field-dependent
filter narrows at low field.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .reconstruction import ReconstructionTrainingStrategy


def field_strength_for(
    x: torch.Tensor, batch_field: Any, source_field: float | None
) -> torch.Tensor:
    """Per-sample source field: the batch's own value, else the declared source field.

    Neither present raises, so the restorer is never run at an unstated field.
    """
    if batch_field is not None:
        return torch.as_tensor(batch_field, device=x.device).reshape(-1).float()
    if source_field is None:
        raise ValueError(
            "FieldWienerStrategy needs the source field: batch['field_strength'] is absent and "
            "training.field_wiener.source_field is unset."
        )
    return torch.full((x.shape[0],), float(source_field), device=x.device)


def target_field_kwargs(model: Any, batch_field_target: Any, x: torch.Tensor) -> dict[str, Any]:
    """``field_strength_target`` for the net: None unless it is target-conditioned (#196)."""
    if not getattr(model, "use_target_field", False):
        return {"field_strength_target": None}
    if batch_field_target is None:
        raise ValueError(
            "FieldWienerNet(use_target_field=True) needs batch['field_strength_target'] "
            "(set data.expose.field_strength_target)."
        )
    b_t = torch.as_tensor(batch_field_target, device=x.device).reshape(-1).float()
    return {"field_strength_target": b_t}


class FieldWienerStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train the field-dependent spectral Wiener restorer (B-2.7)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_wiener", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        cfg = getattr(self.config.training, "field_wiener", None)
        lambda_l1 = self._declared_inline_l1_weight()
        self._fw_source_field = (
            float(cfg.source_field) if cfg is not None and cfg.source_field is not None else None
        )
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
            gen = getattr(self.env, "generator", None)
            self.logging_service.log_info(
                f"[B-2.7] field-dependent spectral Wiener: lambda_l1={lambda_l1}, "
                f"use_field_noise={getattr(gen, 'use_field_noise', '?')} "
                "(lower field -> higher noise PSD -> narrower recoverable band)"
            )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        x = batch["input"]
        b_s = field_strength_for(
            x, batch.get("field_strength"), self._fw_source_field
        )
        inner = unwrap_model(self.env.generator)
        b_t = target_field_kwargs(inner, batch.get("field_strength_target"), x)
        return PreparedInputs(
            model_input=x,
            forward_kwargs={"field_strength": b_s, **b_t},
            batch_context={"target": batch["target"]},
        )

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength: Any = None,
        field_strength_target: Any = None,
        **kwargs: Any,
    ) -> Any:
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        metrics = super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)
        if isinstance(metrics, dict):
            metrics.update(self._score_wiener(input_batch, bc))
        return metrics

    def _score_wiener(self, input_batch: Any, batch_context: dict[str, Any]) -> dict[str, float]:
        """Witnesses: the recoverable band at the batch field + a field-sensitivity of the band.

        ``val_recoverable_band`` = mean radial frequency where the Wiener gain crosses 0.5 at the
        batch's field. ``val_band_field_sensitivity`` = (band at 7T) - (band at 0.1T) on a fixed
        estimate; >0 confirms the field-dependent Wiener narrows the band at low field (the
        mechanism fires), ~0 for the field-blind control. Self-gating; no new YAML knob.
        """
        x = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength")
        source = getattr(self, "_fw_source_field", None)
        if b_s is None and source is not None and isinstance(x, torch.Tensor) and x.ndim >= 2:
            b_s = field_strength_for(x, None, source)
        gen = self.env.generator
        if not isinstance(x, torch.Tensor) or x.numel() == 0 or x.ndim < 2 or b_s is None:
            return {}
        if not hasattr(gen, "recoverable_band"):
            return {}
        with torch.no_grad():
            b_s = torch.as_tensor(b_s, device=x.device).reshape(-1).float()
            hw = (int(x.shape[-2]), int(x.shape[-1]))
            band = float(gen.recoverable_band(b_s, hw))
            hi = float(gen.recoverable_band(torch.tensor([7.0], device=x.device), hw))
            lo = float(gen.recoverable_band(torch.tensor([0.1], device=x.device), hw))
        return {"val_recoverable_band": band, "val_band_field_sensitivity": hi - lo}

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        x0 = batch_context.get("input", input_batch)
        b_s = field_strength_for(
            x0,
            batch_context.get("field_strength", kwargs.get("field_strength")),
            getattr(self, "_fw_source_field", None),
        )
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        gen = self.env.generator
        return gen(
            x0, field_strength=b_s, **target_field_kwargs(unwrap_model(gen), b_t, x0)
        ).clamp(0.0, 1.0)
