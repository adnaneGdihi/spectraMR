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
import torch.nn.functional as F

from spectramr.core.module_utils import unwrap_model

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


def compute_field_wiener_loss(
    model: Any,
    batch: dict[str, Any],
    *,
    lambda_l1: float = 1.0,
    source_field: float | None = None,
) -> dict[str, torch.Tensor]:
    """L1 restoration via the field-conditioned spectral Wiener restorer."""
    x = batch["input"]
    y = batch["target"]
    b_s = field_strength_for(x, batch.get("field_strength"), source_field)
    pred = model(
        x,
        field_strength=b_s,
        **target_field_kwargs(unwrap_model(model), batch.get("field_strength_target"), x),
    )
    loss_l1 = F.l1_loss(pred, y)
    return {
        "loss_total": lambda_l1 * loss_l1,
        "loss_l1": loss_l1,
        # Grad-carrying pair for the loss-SSOT seam (popped in _compute_losses_impl).
        "prediction": pred,
        "target_image": y,
    }


class FieldWienerStrategy(ReconstructionTrainingStrategy):
    """Train the field-dependent spectral Wiener restorer (B-2.7)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="field_wiener", workflows=None
    )

    #: Loss ownership (mrixfields review 2026-09-03): folds the builder's other declared entries (calls the fold or the parent path).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        cfg = getattr(self.config.training, "field_wiener", None)
        self._fw_lambda_l1 = self._declared_inline_l1_weight()
        self._fw_source_field = (
            float(cfg.source_field) if cfg is not None and cfg.source_field is not None else None
        )
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
            gen = getattr(self.env, "generator", None)
            self.logging_service.log_info(
                f"[B-2.7] field-dependent spectral Wiener: lambda_l1={self._fw_lambda_l1}, "
                f"use_field_noise={getattr(gen, 'use_field_noise', '?')} "
                "(lower field -> higher noise PSD -> narrower recoverable band)"
            )

    def _compute_losses_impl(
        self,
        input_batch: Any = None,
        target_batch: Any = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        batch = self._resolve_legacy_batch(input_batch, kwargs)
        if batch is None or not hasattr(batch, "get"):  # dict OR TrainingBatch (canonical pipeline)
            raise ValueError(
                "FieldWienerStrategy requires a mapping batch (dict/TrainingBatch); "
                f"got {type(batch)!r}."
            )
        out = compute_field_wiener_loss(
            self.env.generator,
            batch,
            lambda_l1=self._live_loss_weight("l1"),
            source_field=getattr(self, "_fw_source_field", None),
        )
        # Loss-SSOT seam: fold declarative image losses (hfen/ms_ssim/sobel_edge) onto
        # the inline objective; the inline l1 is skipped by the seam (no double-count).
        pred = out.pop("prediction", None)
        target_image = out.pop("target_image", None)
        if pred is not None and target_image is not None:
            aux = self._apply_builder_image_losses(pred, target_image, out)
            if aux is not None:
                out["loss_total"] = out["loss_total"] + aux
            self._last_prediction = pred
            self._last_target = target_image
        return out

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
