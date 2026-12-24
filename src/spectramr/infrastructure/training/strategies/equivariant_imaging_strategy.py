r"""Equivariant Imaging (EI) reconstruction strategy — Phase A step 3 (un-trap P1.2).

Equivariant Imaging (Chen et al., ICCV 2021) trains a reconstruction network
from undersampled measurements **with no fully-sampled target**. This strategy
emits the reference branch :math:`T_g f(A^* y)` (``context["transformed_recon"]``)
that the registered ``EquivariantSSLReconLoss`` needs to fire (pitfall #16).

Each step computes, for a forward operator :math:`A = M F` built from the
acquisition mask through the complex physics SSOT (``fft2c`` / ``ifft2c``):

* the reconstruction :math:`\hat{x} = f(A^* y)`;
* a measurement-consistency anchor :math:`\lVert A\hat{x} - y\rVert^2`
  (or the nc-χ-aware GSURE risk of the T1 keystone when
  ``robust_correction`` is set — that is the *Robust EI* / ``robust_ei`` arm,
  Chen et al., CVPR 2022); and
* the equivariance term :math:`\lVert f(A T_g \hat{x}) - T_g \hat{x}\rVert`
  for a group element :math:`g` sampled from a brain-appropriate group
  (small-rotation / dihedral, **not** full ``SO(2)``).

The anchor excludes the trivial :math:`f \equiv \text{const}`. Identifiability
(Tachella et al.) requires :math:`A` to break the group symmetry, which the
``ei_sensing_margin`` audit enforces; ``alpha_equivariance == 0`` reduces this to a
measurement-consistency reconstruction, and the step then skips the second
forward and its backward while still drawing the group elements, so the random
stream stays paired with the ``alpha = 1`` arm.

The same ``alpha`` is not the same weight across arms. The measured anchor
averages over the :math:`B \cdot C \cdot H \cdot W` complex k-space entries,
unacquired zeros included (about 78 % at R4), while the equivariance term
averages over the :math:`B \cdot 2 \cdot H \cdot W` reals of the image. The
ratio is fixed within a one-coil or a four-coil pair but differs between them
(about 4x as measured on the M4Raw R4 arms), so ``alpha`` is comparable inside a
pair, not across.

:math:`A = M F` by default, :math:`A = M F S` under ``multicoil_operator`` --
:mod:`spectramr.infrastructure.physics.multicoil_ei_operator` owns that choice
and the identifiability measurement behind it.

``measurement_target: alternate_repetition`` is Rep-EI: the anchor is the declared
``masked_kspace_l2`` against a second repetition, and a k-space network's output is
SENSE-combined before the group acts (``equivariant_imaging_ops``).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.physics.multicoil_ei_operator import (
    MulticoilEIOperator,
)
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.strategies.equivariant_imaging_init import configure
from spectramr.infrastructure.training.strategies.equivariant_imaging_metrics import (
    context_metric_kspace,
    scoring_transform,
    zero_filled_context_metrics,
    zero_filled_metrics,
)
from spectramr.infrastructure.training.strategies.equivariant_imaging_ops import (
    equivariant_imaging_branches,
    model_domains,
)
from spectramr.infrastructure.training.strategies.equivariant_imaging_step import (
    compute_losses,
    consistency_term,
    validation_loss,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.validation_chunking import reconstruction_output
from spectramr.models.losses.equivariant_recon_loss import EquivariantSSLReconLoss

logger = logging.getLogger(__name__)


class EquivariantImagingStrategy(ReconstructionTrainingStrategy):
    r"""Self-supervised reconstruction via Equivariant Imaging.

    Reuses the reconstruction plumbing (k-space → image conversion, generator
    forward) and overrides only the loss: a measurement-consistency anchor plus
    the equivariance penalty routed through the registered
    ``EquivariantSSLReconLoss``. No fully-sampled target is read.

    The ``robust_ei`` registry key selects the *Robust EI* arm; it requires
    ``equivariant_imaging.robust_correction = true`` (the key is a promise, the
    knob must honour it — a contradiction raises rather than silently degrading).
    """

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="equivariant_imaging", workflows=None
    )

    #: Loss ownership (issue #1918). Self-supervised equivariance/measurement-consistency objective -- no ground
    #: truth is used, so no declared image loss can be or is computed.
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = False
    _ZF_BASELINE_METRICS: ClassVar[tuple[str, ...]] = (
        *ReconstructionTrainingStrategy._ZF_BASELINE_METRICS,
        *ReconstructionTrainingStrategy._ZF_OBJECT_METRICS,
    )
    #: The multi-coil operator raises without the batch's coil maps (#2326).
    validates_on_batch_context: ClassVar[bool] = True
    checkpointed_streams: ClassVar[tuple[str, ...]] = ("_rng",)
    # The validation forward reads y from the context (MulticoilEIOperator.prepare).
    validation_reads_context_measurement = True

    #: The band knobs at their schema defaults, on the class so an instance built
    #: without ``__init__`` (the step tests) reads today's behaviour.
    anchor_mask: str = "input"
    anchor_per_selected: bool = False
    band_limited_target: bool = False

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        training = self.config.training
        cfg = getattr(training, "equivariant_imaging", None) if training else None
        if cfg is None:
            raise ValueError(
                "EquivariantImagingStrategy requires a "
                "training.equivariant_imaging config block (group, "
                "alpha_equivariance, ...). None was provided."
            )
        configure(self, cfg)
        logger.info(
            "EquivariantImagingStrategy: group=%s, alpha=%.3g, n_samples=%d, robust=%s, "
            "noise_model=%s, multicoil_operator=%s, measurement_target=%s, emits_kspace=%s, "
            "anchor_mask=%s, anchor_per_selected=%s, band_limited_target=%s, image_support=%s",
            *(self.group_name, self.alpha, self.n_group_samples, self.robust, self.noise_model),
            *(self.multicoil_operator, self.measurement_target, self._emits_kspace),
            *(self.anchor_mask, self.anchor_per_selected, self.band_limited_target),
            "coil_maps" if self.multicoil_operator else "none",
        )

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        if self.logging_service:
            self._log_config_features(self.logging_service)

    def _resolve_equivariant_loss(self) -> EquivariantSSLReconLoss:
        """The EI loss built from config, else the strategy's own registered instance."""
        env_losses = (getattr(self.env, "losses", None) or {}) if self.env else {}
        for fn in env_losses.values():
            if isinstance(fn, EquivariantSSLReconLoss):
                return fn
        if self._owned_ei_loss is None:
            self._owned_ei_loss = EquivariantSSLReconLoss(norm="l2")
        return self._owned_ei_loss

    @classmethod
    def builds_own_model_input_for(cls, config: Any) -> bool:
        """The multi-coil operator SENSE-combines the coils before an image network (#2240)."""
        cfg = config.training.equivariant_imaging if config.training is not None else None
        if cfg is None or not bool(cfg.multicoil_operator):
            return False  # without the block the constructor refuses the arm
        consumes_kspace, _ = model_domains(config)
        return not consumes_kspace

    @classmethod
    def standalone_infer_blocker(cls, config: object) -> str | None:
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_kspace_to_image_bridge,
        )

        cfg = config.training.equivariant_imaging
        consumes_kspace, _ = model_domains(config)
        if (cfg.multicoil_operator and not consumes_kspace) or needs_kspace_to_image_bridge(config):
            return (
                "this EI arm feeds an image network A^H y built inside the training step "
                "(coil maps, mask, measurement); infer has no such builder and would feed "
                "the file to the network as is"
            )
        return None

    @property
    def _owns_zero_filled_baseline(self) -> bool:  # an image network's val_zf_* (#2325)
        return not getattr(self, "_emits_kspace", False)

    def declared_metric_keys(self) -> frozenset[str]:
        """The terms every training step stamps, so the CSV header has their columns (#1682)."""
        return frozenset({"loss_consistency", "loss_equivariance", "ei_group_element"})

    def _prepare_generator_inputs(
        self, batch_context: dict[str, Any], input_batch: torch.Tensor, *, validation: bool = False
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Apply A^H = S^H F^H M when an image network inverts the multi-coil operator."""
        if not getattr(self, "_consumes_kspace", False):
            mc = MulticoilEIOperator.resolve(
                self.multicoil_operator, batch_context, batch_context.get("mask")
            )
            if mc is not None:
                input_batch, batch_context = mc.prepare(batch_context, input_batch)
        return super()._prepare_generator_inputs(batch_context, input_batch, validation=validation)

    def _anchor_weight(self) -> float:
        """The declared weight of ``masked_kspace_l2`` at the live iteration."""
        if "masked_kspace_l2" not in self._weight_table:
            raise ValueError(
                "measurement_target: alternate_repetition scores the declared "
                "masked_kspace_l2, and the loss-weight table has no entry for it."
            )
        return self._live_loss_weight("masked_kspace_l2")

    def _validation_forward(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """The image the training step reconstructs: zero where the maps measure nothing."""
        output = super()._validation_forward(input_batch, batch_context, **kwargs)
        if self._emits_kspace:
            return output
        mc = MulticoilEIOperator.resolve(
            self.multicoil_operator, batch_context, batch_context.get("mask")
        )
        return output if mc is None else mc.restrict(reconstruction_output(output))

    def _context_metric_prediction(self, raw: torch.Tensor, batch_context: dict[str, Any]):
        return context_metric_kspace(raw, batch_context, self.multicoil_operator, self._emits_kspace)

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate on the batch's own measurement, mask and maps: the mixin's bare
        context left the multi-coil operator without maps on every batch (#2326)."""
        context = kwargs.pop("batch_context", None)
        if context is None:
            context = self.validation_batch_context(input_batch, target_batch, batch_data)
        metrics = super().validation_step(
            input_batch, target_batch, batch_data=batch_data, batch_context=context, **kwargs
        )
        if metrics and self._owns_zero_filled_baseline and context is not None:
            # The mixin would grade |k_masked| with the arm's asymmetric transform (#2325).
            mc = MulticoilEIOperator.resolve(self.multicoil_operator, context, context.get("mask"))
            computer, names = self.validation_metrics_computer, self._ZF_BASELINE_METRICS
            transform = scoring_transform(self.config)
            metrics.update(
                zero_filled_metrics(
                    computer, context, target_batch, mc, names, transform=transform, batch_data=batch_data
                )
            )
            metrics.update(zero_filled_context_metrics(computer, context, target_batch, mc, batch_data))
        return metrics

    def _consistency_term(
        self,
        raw_output: torch.Tensor,
        x_hat: torch.Tensor,
        batch_context: dict[str, Any],
        target_batch: torch.Tensor,
        support: torch.Tensor | None,
    ) -> torch.Tensor:
        """The measurement anchor, one owner for the training step and validation's ``val_loss``."""
        return consistency_term(self, raw_output, x_hat, batch_context, target_batch, support)

    def _validation_loss(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        prediction: torch.Tensor,
        batch_context: dict[str, Any],
        batch_data: Any,
    ) -> torch.Tensor:
        """The training anchor on the validation measurement, not an image-vs-k-space L1."""
        return validation_loss(self, target_batch, prediction, batch_context, batch_data)

    def _validation_operator(self, batch_context: dict[str, Any]) -> MulticoilEIOperator | None:
        mask = batch_context["mask"]
        mask_c = mask if mask.is_complex() else mask.to(torch.complex64)
        return MulticoilEIOperator.resolve(self.multicoil_operator, batch_context, mask_c)

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        return compute_losses(self, input_batch, target_batch, epoch, **kwargs)


__all__ = ["EquivariantImagingStrategy", "equivariant_imaging_branches"]
