"""Cross-field relaxometry inversion with Bloch resynthesis (MRIxFields2026, 2.1).

Task 1 (arbitrary field -> 7T) as a relaxometry problem: the
:class:`RelaxometryEncoder` estimates ``(rho, T1_ref, T2)`` + a dispersion exponent
``beta`` from the MULTI-CONTRAST source stack, transports ``T1`` across field by the
empirical power law, and re-evaluates the frozen SPGR signal operator at 7T; a
high-pass residual is confined to the opaque band. A reconstruction-family strategy
(single optimizer, like the sibling ``bloch_field``) that computes its objective
inline:

* paired L1 + folded LPIPS on the 7T synthesis;
* **source-consistency** ``||render(params, b_s) - y_s||_1`` (Proposition 3, the
  identify-then-resynthesise loop);
* **dispersion-prior** keeping ``beta in [0.3, 0.4]``;
* **segmentation-consistency** (reused ``segmentation_dice``) on a frozen differentiable
  segmenter — targets the challenge Dice / volume-consistency metrics.

Every inline weight is read from ``loop_state.loss_weight_overrides`` so a
``loss_schedule:`` block drives the curriculum (source-consistency first, then ramp
seg-consistency once the physics inversion is established).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.listed_loss_build import build_listed_losses
from spectramr.infrastructure.training.strategies.loss_folding import scheduled_overrides
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.models.losses.registry import create_loss

from .engine import LossTerm, Prediction, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term, graded_loss

_SEGMENTER_BACKENDS = ("none", "label_dice")


class _IntensitySoftSegmenter(nn.Module):
    """Frozen, differentiable, contrast-agnostic soft segmenter (label_dice backend).

    Maps a magnitude image to ``K`` soft intensity classes via fixed Gaussian bumps at
    evenly-spaced centres in ``[0, 1]``: ``logits_k = -(x - c_k)^2 / temp``. No learned
    parameters (a fixed teacher), fully differentiable in the image — enough to make
    the seg-consistency term a genuine structural signal locally without a pretrained
    SynthSeg. On the cluster a real differentiable SynthSeg replaces it.
    """

    def __init__(self, n_classes: int = 6, temp: float = 0.02) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2; got {n_classes}.")
        self.temp = float(temp)
        centres = torch.linspace(0.0, 1.0, n_classes).view(1, n_classes, 1, 1)
        self.register_buffer("centres", centres)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -((x - self.centres) ** 2) / self.temp


class BlochSynthesisStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Relaxometry inversion + dispersion transport + SPGR resynthesis (idea 2.1)."""

    reads_raw_batch_target = True

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="bloch_synth", workflows=None
    )

    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"segmentation_dice"})

    #: Loss ownership (mrixfields review 2026-09-03): folds the builder's other declared entries (calls the fold or the parent path).
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1", "segmentation_dice"})
    folds_image_losses: ClassVar[bool | None] = True

    validation_restored_state: ClassVar[tuple[str, ...]] = ("last_dispersion_beta",)

    _SUPPORTED_CONDITION_SOURCES = ("field_strength", "contrast_id")

    #: ``segmentation_dice`` is computed inline above (``w_seg * loss_seg``), so the
    #: fold must skip it. Declaring it on ``losses.image_losses`` is nonetheless
    #: required for the ``seg_consistency`` curriculum rule: the schedule controller
    #: resolves a rule's base weight through the loss-weight SSOT, which sees only
    #: ``losses.*`` — a target living solely in ``training.bloch_synth`` raises at the
    #: trigger iteration. ``bloch_source_consistency`` / ``dispersion_prior`` are not
    #: registered losses, so they can never reach ``env.losses`` and need no skip.

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "bloch_synth", None)

        def _get(name: str, default: float) -> float:
            return float(getattr(cfg, name, default)) if cfg is not None else default

        self._source_consistency_weight = _get("source_consistency_weight", 1.0)
        self._seg_consistency_weight = _get("seg_consistency_weight", 0.5)
        self._dispersion_prior_weight = _get("dispersion_prior_weight", 0.1)
        self._residual_weight = _get("residual_weight", 0.25)
        lo, hi = 0.3, 0.4
        if cfg is not None and getattr(cfg, "dispersion_beta_bounds", None) is not None:
            lo, hi = float(cfg.dispersion_beta_bounds[0]), float(cfg.dispersion_beta_bounds[1])
        backend = str(getattr(cfg, "segmenter_backend", "label_dice") or "label_dice")
        if backend not in _SEGMENTER_BACKENDS:
            raise ValueError(
                f"bloch_synth: unsupported segmenter_backend={backend!r}; supported "
                f"{_SEGMENTER_BACKENDS} (a differentiable teacher; real SynthSeg is a "
                "cluster-side follow-up)."
            )
        self._segmenter_backend = backend
        # Move the frozen segmenter (its ``centres`` buffer) to the training device —
        # the strategy is not an nn.Module, so it is not swept there automatically, and
        # a CPU buffer vs CUDA image crashes the seg term on step 1 of any GPU run.
        self._segmenter = (
            _IntensitySoftSegmenter().to(self.device) if backend == "label_dice" else None
        )
        # Registered loss modules ARE the runtime path (weight applied by the strategy).
        if self._weight_table.get("l1") is None:
            raise ValueError(
                "bloch_synth: the paired fidelity term needs losses.image_losses to declare "
                "{name: l1, weight: ...}; it is no longer hard-coded to 1.0."
            )
        self._source_loss = create_loss("bloch_source_consistency", weight=1.0)
        self._dispersion_prior = create_loss("dispersion_prior", weight=1.0, lo=lo, hi=hi)
        # require_segmenter follows availability: if we have one, demand it (no silent
        # no-op); if the arm turned seg off (weight 0), it is never called.
        self._seg_loss = self._build_seg_loss()
        self.last_dispersion_beta: torch.Tensor | None = None

        if getattr(self, "logging_service", None):
            self.logging_service.log_info(
                "BlochSynthesisStrategy: w(src="
                f"{self._source_consistency_weight},seg={self._seg_consistency_weight},"
                f"disp={self._dispersion_prior_weight},resid={self._residual_weight}) "
                f"beta_bounds=[{lo},{hi}] segmenter={backend}"
            )

    def _build_seg_loss(self) -> nn.Module:
        return build_listed_losses(
            self.config.losses,
            ("segmentation_dice",),
            self.device,
            fixed={"segmentation_dice": {"require_segmenter": self._segmenter is not None}},
        )["segmentation_dice"]

    def _scheduled(self) -> dict[str, float]:
        return scheduled_overrides(self)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """Paired L1, source consistency and dispersion prior, the optional segmentation term."""
        sched = self._scheduled()
        own: list[LossTerm] = [
            Term("loss_paired", graded_loss("l1"), "l1"),
            Term(
                "loss_bloch_source_consistency",
                self._source_consistency,
                sched.get("bloch_source_consistency", self._source_consistency_weight),
            ),
            Term(
                "loss_dispersion_prior",
                lambda ctx: self._dispersion_prior(ctx.prediction.intermediates[1]),
                sched.get("dispersion_prior", self._dispersion_prior_weight),
            ),
        ]
        weight = self._segmentation_weight(sched)
        if weight > 0:
            own.append(
                Term(
                    "loss_seg_consistency",
                    lambda ctx: self._seg_loss(
                        ctx.graded.pred, ctx.target, context={"segmenter": self._segmenter}
                    ),
                    weight,
                )
            )
        own.append(Term("dispersion_beta_mean", self._record_beta, None))
        return tuple(own)

    def _segmentation_weight(self, sched: dict[str, float]) -> float:
        """losses.segmentation_dice and training.bloch_synth must agree when both declare it."""
        if self._weight_table.get("segmentation_dice") is not None:
            return self._live_or_static_weight("segmentation_dice", self._seg_consistency_weight)
        return sched.get(
            "seg_consistency", sched.get("segmentation_dice", self._seg_consistency_weight)
        )

    def _source_consistency(self, ctx: StepContext) -> torch.Tensor:
        """The source render against the first (T1w) channel: SPGR renders one contrast."""
        return self._source_loss(ctx.prediction.intermediates[0], ctx.prepared.model_input[:, 0:1])

    def _record_beta(self, ctx: StepContext) -> torch.Tensor:
        self.last_dispersion_beta = ctx.prediction.intermediates[1].detach().mean()
        return self.last_dispersion_beta

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        b_t = batch.get("field_strength_target")
        if b_t is None:
            raise ValueError(
                "BlochSynthesisStrategy needs 'field_strength_target' (set "
                "data.expose_field_strength_target on the mrixfields dataset)."
            )
        return PreparedInputs(
            batch["input"],  # [B, C_src, H, W] multi-contrast source stack
            batch_context={
                "target": batch["target"],
                "field_strength": batch["field_strength"],
                "field_strength_target": b_t,
            },
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        gen: Any = self.env.generator
        x, context = prepared.model_input, prepared.batch_context
        params = gen.predict_parameters(x)  # (rho, T1_ref, T2, beta), grad-carrying
        y_det = gen.render(params, context["field_strength_target"])
        resid = gen.opaque_residual(y_det, x)
        y_hat = (y_det + self._residual_weight * resid).clamp(0.0, 1.0)
        y_src = gen.render(params, context["field_strength"])
        return Prediction(y_hat, intermediates=[y_src, params[3]])

    def validation_step(
        self,
        input_batch: Any,
        target_batch: Any,
        field_strength_target: Any = None,
        contrast_id: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fold the per-sample target field into batch_context so the inherited
        reconstruction validation renders the RelaxometryEncoder at 7T (pitfall #18)."""
        bc = kwargs.pop("batch_context", None) or {}
        if field_strength_target is not None:
            bc["field_strength_target"] = field_strength_target
        if contrast_id is not None:
            bc["contrast_id"] = contrast_id
        return super().validation_step(input_batch, target_batch, batch_context=bc, **kwargs)

    def _validation_forward(
        self, input_batch: Any, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validation synthesis, blended at the SAME ``residual_weight`` as training.

        The inherited reconstruction validation calls ``generator.forward`` directly,
        which blends the opaque residual at weight 1.0 — but ``_compute_losses_impl``
        optimises ``y_det + residual_weight * resid`` (0.25 by default). Scoring
        val_synthseg_dice / SSIM and selecting the early-stopping checkpoint on a
        different image than the training objective mis-ranks checkpoints, so replicate
        the training blend exactly here.
        """
        x0 = batch_context.get("input", input_batch)
        b_t = batch_context.get("field_strength_target", kwargs.get("field_strength_target"))
        if b_t is None:
            raise ValueError(
                "BlochSynthesisStrategy validation requires per-sample "
                "'field_strength_target'. Set data.expose_field_strength_target on "
                "the mrixfields dataset."
            )
        b_t = b_t.to(x0.device)
        gen = self.env.generator
        params = gen.predict_parameters(x0)
        y_det = gen.render(params, b_t)
        resid = gen.opaque_residual(y_det, x0)
        return (y_det + self._residual_weight * resid).clamp(0.0, 1.0)
