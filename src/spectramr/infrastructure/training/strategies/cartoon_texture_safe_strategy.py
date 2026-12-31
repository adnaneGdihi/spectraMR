"""Cartoon-texture safe-restoration training (MICCAI MRIxFields2026, B-2.5).

Trains a restorer (any image->image generator, e.g. ``configurable_unet``) with
``L1 + lambda_ct * cartoon_texture_safe`` — the BV/G decomposition loss
(:class:`~spectramr.models.losses.cartoon_texture_loss.CartoonTextureSafeLoss`) that matches the
CARTOON (structure) hard and the TEXTURE loosely, CONFINING hallucination to texture so the
restorer cannot invent false anatomy. The detail prior is parameter-free, so the one-knob
ablation (``lambda_ct=0``) is an EXACT param-matched L1-only control.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.cartoon_texture_loss import CartoonTextureSafeLoss
from spectramr.models.losses.registry import create_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term, graded_loss, shared_parts
from .reconstruction import ReconstructionTrainingStrategy


class CartoonTextureSafeStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a restorer with the cartoon-texture hallucination-confinement prior (B-2.5)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="cartoon_texture_safe", workflows=None
    )

    #: Loss ownership (mrixfields review 2026-09-03): computes its objective inline and folds NOTHING else: any other declared image loss is a decoy.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = False

    _ct_loss: CartoonTextureSafeLoss

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        cfg = getattr(self.config.training, "cartoon_texture_safe", None)

        def _g(name: str, default: float) -> float:
            return float(getattr(cfg, name, default)) if cfg is not None else default

        lambda_l1 = self._declared_inline_l1_weight()
        self._ct_lambda_ct = _g("lambda_ct", 0.5)
        self._ct_loss = create_loss(
            "cartoon_texture_safe",
            tv_weight=_g("tv_weight", 0.15),
            n_iter=int(_g("n_iter", 40)),
            cartoon_weight=_g("cartoon_weight", 1.0),
            texture_weight=_g("texture_weight", 0.3),
            texture_pool=int(_g("texture_pool", 4)),
        )
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
            ct = self._ct_loss
            # Stamp ALL resolved knobs into the run log (pitfall #15 obligation c).
            self.logging_service.log_info(
                f"[B-2.5] cartoon-texture safe restoration: lambda_l1={lambda_l1}, "
                f"lambda_ct={self._ct_lambda_ct}, tv_weight={ct.tv_weight}, n_iter={ct.n_iter}, "
                f"cartoon_weight={ct.cartoon_weight}, texture_weight={ct.texture_weight}, "
                f"texture_pool={ct.texture_pool} (cartoon=hard structure match, texture=loose -> "
                "hallucination confined to texture)"
            )

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """L1 to the clean target plus the cartoon-texture prior, logged as its two parts."""
        ct, lam = self._ct_loss, self._ct_lambda_ct

        def prior(ctx: StepContext) -> dict[str, torch.Tensor]:
            # At weight 0 the prior is only logged, so it needs no backward.
            pred = ctx.graded.pred if lam else ctx.graded.pred.detach()
            return ct.compute(pred, ctx.target)

        part = shared_parts(prior)
        return (
            Term("loss_l1", graded_loss("l1"), "l1"),
            Term("loss_cartoon", part("loss_cartoon"), lam * ct.cartoon_weight),
            Term("loss_texture", part("loss_texture"), lam * ct.texture_weight),
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        return PreparedInputs(
            model_input=batch["input"], batch_context={"target": batch["target"]}
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        pred = self.env.generator(prepared.model_input)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        return Prediction(pred)

    def _validation_witnesses(
        self, input_batch: Any, target_batch: Any, batch_context: Any
    ) -> dict[str, float]:
        return self._score_cartoon(input_batch, target_batch, batch_context or {})

    def _score_cartoon(
        self, input_batch: Any, target_batch: Any, batch_context: dict[str, Any]
    ) -> dict[str, float]:
        """Safety witness ``val_cartoon_fidelity`` in [0,1] — agreement of the restored CARTOON
        (structure) with the target's. ~1 = structure faithfully restored (no hallucination); a
        drop flags that the restorer is inventing/distorting structure. Self-gating; no new knob.
        """
        x = batch_context.get("input", input_batch)
        if not isinstance(x, torch.Tensor) or x.numel() == 0 or x.ndim < 2:
            return {}
        if not isinstance(target_batch, torch.Tensor) or target_batch.numel() == 0:
            return {}
        with torch.no_grad():
            pred = self.env.generator(x)
            if isinstance(pred, (tuple, list)):
                pred = pred[0]
            pred = pred.clamp(0.0, 1.0)
            fid = float(self._ct_loss.cartoon_fidelity(pred, target_batch))
        return {"val_cartoon_fidelity": fid}

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        x0 = batch_context.get("input", input_batch)
        pred = self.env.generator(x0)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        return pred.clamp(0.0, 1.0)
