"""Scattering-Besov detail-prior training (MICCAI MRIxFields2026, B-1.3).

Trains a :class:`~spectramr.models.generators.scattering_field_translator.ScatteringFieldTranslator`
(source-field-conditioned ->7T) with ``L1 + lambda_scatter * scattering_besov`` — the wavelet
scattering + Besov detail prior (:class:`~spectramr.models.losses.scattering_besov_loss.\
ScatteringBesovLoss`) that drives high-frequency 7T detail synthesis L1 alone under-produces
(blur). The detail prior is parameter-free (fixed filterbank), so the one-knob ablation
(``lambda_scatter=0``) is an EXACT param-matched L1-only control.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.core.metrics.registry import shared_metric
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.scattering_besov_loss import ScatteringBesovLoss

from .engine import LossTerm, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term, graded_loss, shared_parts
from .reconstruction import ReconstructionTrainingStrategy


class ScatteringBesovStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train the ->7T translator with the scattering-Besov detail prior (B-1.3)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="scattering_besov", workflows=None
    )

    #: The step engine folds the other declared image entries.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1", "scattering_besov"})
    folds_image_losses: ClassVar[bool | None] = True

    #: ``(input, output)`` of the last validation forward, for ``_score_detail``.
    _last_render: tuple[torch.Tensor, torch.Tensor] | None = None

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        cfg = getattr(self.config.training, "scattering_besov", None)

        def _g(name: str, default: float) -> float:
            return float(getattr(cfg, name, default)) if cfg is not None else default

        self._declared_inline_l1_weight()  # raises when losses.image_losses declares no l1
        self._sb_lambda_scatter = _g("lambda_scatter", 0.5)
        self._scatter_loss = create_loss(
            "scattering_besov",
            n_scales=int(_g("n_scales", 3)),
            n_orientations=int(_g("n_orientations", 4)),
            besov_s=_g("besov_s", 1.0),
            scatter_weight=_g("scatter_weight", 1.0),
            besov_weight=_g("besov_weight", 1.0),
        )
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
            self.logging_service.log_info(
                f"[B-1.3] scattering-Besov detail prior: lambda_scatter={self._sb_lambda_scatter}, "
                f"n_scales={self._scatter_loss.n_scales}, n_orient={self._scatter_loss.n_orientations}, "
                f"besov_s={self._scatter_loss.besov_s} (filterbank is parameter-free)"
            )

    def _scatter_module(self) -> ScatteringBesovLoss:
        sl = self._scatter_loss
        gen = getattr(self.env, "generator", None)
        if gen is not None:
            sl = sl.to(next(gen.parameters()).device)
        return sl

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """L1 plus the two parts of the detail prior."""
        module, lam = self._scatter_module(), self._sb_lambda_scatter

        def prior(ctx: StepContext) -> dict[str, torch.Tensor]:
            # At weight 0 the prior is only logged, so it needs no backward.
            pred = ctx.graded.pred if lam else ctx.graded.pred.detach()
            return module.compute(pred, ctx.target)

        part = shared_parts(prior)
        return (
            Term("loss_l1", graded_loss("l1"), "l1"),
            Term("loss_scatter", part("loss_scatter"), lam * module.scatter_weight),
            Term("loss_besov", part("loss_besov"), lam * module.besov_weight),
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        x, y = batch["input"], batch["target"]
        if "field_strength" not in batch:
            # The Tier-2 probe injects this key, so a green --probe does not prove the real path.
            raise ValueError(
                "ScatteringBesovStrategy requires batch['field_strength'] (the source field, "
                "Tesla). Use data.dataset_type='mrixfields' (which emits per-sample "
                f"field_strength). Got batch keys: {sorted(batch.keys())}."
            )
        return PreparedInputs(
            model_input=x,
            forward_kwargs={
                "field_strength": batch["field_strength"].reshape(-1).float(),
                "contrast_id": batch.get("contrast_id"),
            },
            batch_context={"target": y},
        )

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample source field + contrast id into batch_context (gated seam)."""
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength is not None:
            bc["field_strength"] = field_strength
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        self._last_render = None
        metrics = super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)
        if isinstance(metrics, dict):
            metrics.update(self._score_detail(input_batch, target_batch, bc))
        self._last_render = None
        return metrics

    def _score_detail(
        self, input_batch: Any, target_batch: Any, batch_context: dict[str, Any]
    ) -> dict[str, float]:
        """Mechanism-fires monitor: how close is the prediction's DETAIL ENERGY to the target's?

        Emits ``val_detail_energy_ratio`` = mean wavelet-modulus energy of the prediction divided
        by the target's. ~1.0 means the detail prior is working (the synthesised 7T detail matches
        the target's richness); <<1.0 means the output is over-smooth/blurred (the prior has not
        fired). ``val_detail_energy_target`` is logged for provenance. Self-gating; no new knob.
        """
        x = batch_context.get("input", input_batch)
        if not isinstance(x, torch.Tensor) or x.numel() == 0 or x.ndim < 2:
            return {}
        b_s = batch_context.get("field_strength")
        if b_s is None:
            return {}
        sl = self._scatter_module()
        with torch.no_grad():
            if self._last_render is not None and self._last_render[0] is x:
                pred = self._last_render[1]
            else:
                pred = self._validation_forward(x, batch_context)
            e_pred = float(sl.detail_energy(pred))
            out: dict[str, float] = {}
            if isinstance(target_batch, torch.Tensor) and target_batch.numel() > 0:
                e_tgt = float(sl.detail_energy(target_batch))
                out["val_detail_energy_target"] = e_tgt
                ratio = shared_metric("offset_quotient", pred.device)
                out["val_detail_energy_ratio"] = ratio(e_pred, e_tgt)
            else:
                out["val_detail_energy_pred"] = e_pred
        return out

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation = ->7T render conditioned on the source field; clamp [0,1]."""
        x0 = batch_context.get("input", input_batch)
        b_s = batch_context.get("field_strength", kwargs.get("field_strength"))
        if b_s is None:
            raise ValueError(
                "ScatteringBesovStrategy validation requires per-sample 'field_strength' (source)."
            )
        b_s = torch.as_tensor(b_s, device=x0.device).reshape(-1).float()
        out = self.env.generator(
            x0,
            field_strength=b_s,
            contrast_id=batch_context.get("contrast_id", kwargs.get("contrast_id")),
        ).clamp(0.0, 1.0)
        self._last_render = (x0, out.detach())
        return out
