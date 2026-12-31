"""Guided Super-Resolution Training Strategy.

Reference-guided ULF-to-HF volumetric enhancement strategy. The model receives:
- Full ULF volume (low-field, noisy, low-contrast) → anatomical content
- Partial HF reference (a single slice or small slab from a real HF scan of
  the SAME subject) → quality/contrast exemplar

The output is a full HF-quality volume preserving the contrast of the ULF input.

The reference slices are encoded into one style code shared by every slice of the
volume. Training draws them from the paired ground truth of each depth window;
validation takes the central slab of the whole scan. Both score only the other slices.

Key insight: The existing disentangled architecture's content/style separation
maps naturally to this problem:
- Content encoder → extracts anatomical structure from full ULF (field-invariant)
- Style encoder → extracts quality/contrast features from partial HF (field-specific)
- Generator → combines both to produce HF-quality output with ULF anatomy

Reference:
    Li et al., "Reference-Based Image Super-Resolution with Deformable
    Attention Transformer," ECCV, 2022.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping
from typing import Any, ClassVar, cast

import torch
import torch.nn.functional as F

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.registry import shared_metric
from spectramr.core.volume_layout import fold_depth_into_batch
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput, accepts_step_io
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    DeclaredLossComputer,
    LossInputs,
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
    NamedTotal,
    own_loss_computer,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.guided_sr_losses import (
    build_guided_sr_criteria,
    used_criteria_kwargs,
)
from spectramr.infrastructure.training.strategies.mixins.adversarial import (
    AdversarialMixin,
    set_critic_trainable,
)
from spectramr.infrastructure.training.strategies.mixins.reconstruction import (
    ReconstructionMixin,
)
from spectramr.infrastructure.training.strategies.strategy_settings import strategy_block
from spectramr.infrastructure.training.strategies.validation_windowing import chunk_size_of
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers import UnifiedReconstructionLossComputer

logger = logging.getLogger(__name__)


class GuidedSuperResolutionStrategy(
    InlineObjectiveMixin, BaseTrainingStrategy, ReconstructionMixin, AdversarialMixin
):
    """Reference-guided ULF-to-HF super-resolution training strategy.

    Training loop:
        1. Sample paired (ULF_full, HF_full) from dataset
        2. Extract K contiguous slices from HF_full as reference
        3. Content = ContentEncoder(slice of [ULF_full, zero-padded reference])
        4. Style = mean of StyleEncoder over the K reference slices (one per volume)
        5. Output = Generator(Content, Style), slice by slice
        6. Loss = Reconstruction, SSIM and HFEN on the non-reference slices + Reference
           consistency + Adversarial
    """

    capabilities = StrategyCapabilities(
        paradigm="guided_sr",
        # val_psnr here is -10 log10 of the total configured loss, not the registered psnr.
        emitted_metrics=frozenset({"val_psnr"}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: The ``training.<block>`` this strategy reads its reference and loss-weight knobs from.
    settings_block: ClassVar[str] = "guided_sr"

    inference_family: ClassVar[str | None] = "disentangled"
    #: Neither train_step nor validation_step runs _prepare_model_input: both feed the input as loaded.
    prepares_model_input: ClassVar[bool] = False
    #: Validation is handed [B, C, H, W, D]: the reference slab is cut along depth.
    validation_keeps_depth: ClassVar[bool] = True

    required_losses: ClassVar[Mapping[str, str]] = {
        "ssim": "image_losses",
        "hfen": "image_losses",
    }
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True

    def _setup_strategy_specific_components(self) -> None:
        """Initialize guided SR-specific components."""
        super()._setup_strategy_specific_components()
        block = strategy_block(self.config, "guided_sr")

        # Reference extraction config
        self._ref_slab_size = block.reference_slab_size
        self._ref_mode = block.reference_mode

        # Loss weights
        self._lambda_recon = block.lambda_recon
        self._lambda_adv = block.lambda_adv
        self._lambda_ref_consistency = block.lambda_ref_consistency
        self._lambda_content_preservation = block.lambda_content_preservation

        # SSOT: Use UnifiedReconstructionLossComputer for reconstruction losses
        self.loss_computer = UnifiedReconstructionLossComputer(
            config=self.config, device=self.device
        )
        # SSOT: Use registry losses for adversarial and reference consistency
        criteria = build_guided_sr_criteria(block, self.device)
        self._bce_loss, self._ref_criterion, self._content_criterion = (
            criteria.bce,
            criteria.ref,
            criteria.content,
        )
        self._ssim_loss, self._hfen_loss = criteria.ssim, criteria.hfen
        self.guided_sr_provenance = used_criteria_kwargs(criteria)
        self._require_whole_scans(self.config.data.sampling)
        self._val_slice_chunk = chunk_size_of(self.config)

        logger.info(
            "GuidedSR setup: ref_mode=%s, val_ref_mode=%s, ref_slab_size=%d, "
            "λ_recon=%.1f, λ_adv=%.1f, λ_ref=%.1f, λ_content=%.1f",
            self._ref_mode,
            self._validation_ref_mode,
            self._ref_slab_size,
            self._lambda_recon,
            self._lambda_adv,
            self._lambda_ref_consistency,
            self._lambda_content_preservation,
        )

    def _snapshot_context(self) -> dict[str, Any]:
        """Stamp the criterion arguments the run built into the snapshot."""
        extra = super()._snapshot_context()
        extra["guided_sr"] = {k: dict(v) for k, v in self.guided_sr_provenance.items()}
        extra["guided_sr_reference"] = {
            "reference_mode": self._ref_mode,
            "reference_slab_size": self._ref_slab_size,
            "validation_reference_mode": self._validation_ref_mode,
            "validation_slice_chunk": self._val_slice_chunk,
        }
        return extra

    @staticmethod
    def _require_whole_scans(sampling: Any) -> None:
        """Raises: ValueError: validation would be served depth windows, not whole scans."""
        if sampling.enable_slice_2d and not sampling.val_whole_volume:
            raise ValueError(
                "guided_sr takes one reference slab per scan at validation: set "
                "data.sampling.val_whole_volume true"
            )

    def _decode_scan(
        self, generator: Any, content: torch.Tensor, style_source: torch.Tensor
    ) -> torch.Tensor:
        """Decode a depth-last scan ``validation.loader.chunk_size`` slices per call."""
        outputs = []
        for part in content.split(self._val_slice_chunk or content.shape[-1], dim=-1):
            output = generator(part, style_source, pool_style_over_depth=True)
            outputs.append(output[0] if isinstance(output, tuple) else output)
        return torch.cat(outputs, dim=-1)

    @property
    def _validation_ref_mode(self) -> str:
        """The deterministic twin of the training mode: the central slice or slab."""
        return "center_slab" if self._ref_mode.endswith("slab") else "center_slice"

    @staticmethod
    def _to_4d(x: torch.Tensor) -> torch.Tensor:
        """Project a (possibly 5-D) volume to ``[B, C, H, W]`` for 2-D losses.

        ``SSIMLoss``/``HFENLoss`` are 2-D image losses (``B, C, H, W = x.shape``
        in ``HFENLoss.forward``), so a 5-D ``[B, C, H, W, D]`` volume is folded
        depth-into-batch (the same projection the 2-D PatchGAN path uses). 4-D
        tensors pass through unchanged.
        """
        return fold_depth_into_batch(x)[0][0]

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """SSIM and HFEN on the scored slices, the two anchors, and the critic when there is one."""
        terms = (
            Term("ssim", lambda ctx: self._ssim_loss(*self._scored_rows(ctx)), "ssim"),
            Term("hfen", lambda ctx: self._hfen_loss(*self._scored_rows(ctx)), "hfen"),
            Term("ref_consistency", self._reference_consistency, self._lambda_ref_consistency),
            Term("content_preserve", self._content, self._lambda_content_preservation),
        )
        if getattr(self.env, "discriminator", None) is None:
            return terms
        return (*terms, Term("adv_gen", self._adversarial, self._lambda_adv))

    def _scored_rows(self, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        """The pair as 2-D rows: SSIM and HFEN are image losses."""
        return self._to_4d(ctx.graded.pred), self._to_4d(cast(torch.Tensor, ctx.graded.target))

    def _reference_consistency(self, ctx: StepContext) -> torch.Tensor:
        slab, hf_target = ctx.step.extras["slab"], cast(torch.Tensor, ctx.step.target_batch)
        return self._ref_criterion(ctx.prediction.output[..., slab], hf_target[..., slab])

    def _content(self, ctx: StepContext) -> torch.Tensor:
        """The output against the low-field input it must keep the anatomy of."""
        output, ulf_input = ctx.prediction.output, cast(torch.Tensor, ctx.step.input_batch)
        if output.shape[2:] != ulf_input.shape[2:]:
            output = F.interpolate(
                output, size=ulf_input.shape[2:], mode="trilinear", align_corners=False
            )
        return self._content_criterion(output, ulf_input)

    def _adversarial(self, ctx: StepContext) -> torch.Tensor:
        scores = self.env.discriminator(fold_depth_into_batch(ctx.prediction.output)[0][0])
        return self._bce_loss(scores, torch.ones_like(scores))

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        feed = step.extras["combined_input"]
        return PreparedInputs(feed, batch_context={"style": feed[..., step.extras["slab"]]})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        output = self.env.generator(
            prepared.model_input, prepared.batch_context["style"], pool_style_over_depth=True
        )
        # DisentangledMRI also returns its style posterior.
        return Prediction(output[0] if isinstance(output, tuple) else output)

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        """The slices outside the reference: its ground truth is in the input channel."""
        slab, target = step.extras["slab"], cast(torch.Tensor, step.target_batch)
        return LossInputs(
            pred=self._outside(prediction.output, slab), target=self._outside(target, slab)
        )

    def _step_computer(
        self, terms: tuple[LossTerm, ...]
    ) -> tuple[DeclaredLossComputer, dict[str, Any]]:
        computer, declared = own_loss_computer(self, terms)
        return NamedTotal(computer, "recon", self._lambda_recon), declared

    def _extract_reference(
        self,
        hf_volume: torch.Tensor,
        mode: str = "random_slice",
    ) -> tuple[torch.Tensor, int]:
        """Take the partial HF reference out of the paired HF volume.

        Args:
            hf_volume: HF volume [B, C, H, W, D].
            mode: ``random_slice``, ``random_slab``, ``center_slice`` or ``center_slab``.

        Returns:
            The reference slices [B, C, H, W, K] and the depth index of the first.

        Raises:
            ValueError: On an unknown mode, a batch with no depth axis, or a reference that
                would cover the whole depth.
        """
        if hf_volume.ndim != 5:
            raise ValueError(
                f"guided_sr needs a [B, C, H, W, D] volume, got a {hf_volume.ndim}-D batch: "
                "a 2-D batch has no partial reference, only the target itself."
            )

        depth = hf_volume.shape[-1]
        k = min(self._ref_slab_size, depth)

        if mode == "random_slice":
            start, k = random.randint(0, depth - 1), 1
        elif mode == "random_slab":
            start = random.randint(0, depth - k)
        elif mode == "center_slice":
            start, k = depth // 2, 1
        elif mode == "center_slab":
            start = depth // 2 - k // 2
        else:
            msg = f"Unknown reference mode: {mode}"
            raise ValueError(msg)
        if k >= depth:
            raise ValueError(
                f"guided_sr reference covers {k} of {depth} slices: it would be the whole target."
            )
        return hf_volume[..., start : start + k], start

    def _build_reference_input(
        self,
        ulf_volume: torch.Tensor,
        hf_reference: torch.Tensor,
        start: int,
    ) -> torch.Tensor:
        """Concatenate the ULF volume with the reference zero-padded to its depth.

        Args:
            ulf_volume: ULF volume [B, C, H, W, D].
            hf_reference: Reference slices [B, C, H, W, K].
            start: Depth index the slices were taken from.

        Returns:
            Model input [B, 2C, H, W, D].
        """
        hf_padded = torch.zeros_like(ulf_volume)
        hf_padded[..., start : start + hf_reference.shape[-1]] = hf_reference
        return torch.cat([ulf_volume, hf_padded], dim=1)

    def _reference_feed(
        self, ulf_volume: torch.Tensor, hf_volume: torch.Tensor, mode: str
    ) -> tuple[torch.Tensor, slice]:
        """The model input with its reference, and the depth slab the reference covers."""
        reference, start = self._extract_reference(hf_volume, mode=mode)
        slab = slice(start, start + reference.shape[-1])
        return self._build_reference_input(ulf_volume, reference, start), slab

    @staticmethod
    def _outside(volume: torch.Tensor, slab: slice) -> torch.Tensor:
        """The depth slices of ``volume`` that are not in ``slab``."""
        return torch.cat((volume[..., : slab.start], volume[..., slab.stop :]), dim=-1)

    @accepts_step_io
    def train_step(
        self,
        batch: Any,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute one training step for guided super-resolution.

        Args:
            batch: Training batch containing ULF and HF paired data.
            epoch: Current epoch.
            **kwargs: Additional arguments.

        Returns:
            Dict of loss values and metrics.
        """
        device = self.device
        generator = self.env.generator
        generator.train()

        # Extract paired data
        ulf_input = batch.get("input", batch.get("source"))
        hf_target = batch.get("target", batch.get("source_b"))

        if ulf_input is None or hf_target is None:
            msg = "Batch must contain paired ULF input and HF target"
            raise ValueError(msg)

        ulf_input = ulf_input.to(device, non_blocking=True)
        hf_target = hf_target.to(device, non_blocking=True)

        # ULF + zero-padded HF reference, simulated from the ground truth
        combined_input, slab = self._reference_feed(ulf_input, hf_target, self._ref_mode)
        style_input = combined_input[..., slab]

        # Generator forward pass
        def gen_closure() -> torch.Tensor:
            if getattr(self.env, "discriminator", None) is not None:
                # Else accumulated generator gradients reach the critic's update.
                set_critic_trainable(self.env.discriminator, False)
            losses = self._compute_losses_impl(
                ulf_input, hf_target, epoch, combined_input=combined_input, slab=slab
            )

            # A non-finite total is left to the executor's pre-backward guard, the
            # one owner of that rule; a second check here raised under AMP too,
            # where the GradScaler is meant to skip the step (#1471).
            return losses["g_total_loss"]

        # Discriminator step (if available)
        def disc_closure() -> torch.Tensor:
            if not hasattr(self.env, "discriminator") or self.env.discriminator is None:
                return torch.tensor(0.0, device=device)
            if not hasattr(self.env, "opt_d") or self.env.opt_d is None:
                return torch.tensor(0.0, device=device)
            disc = self.env.discriminator
            set_critic_trainable(disc, True)

            with torch.no_grad():
                hf_output = generator(combined_input, style_input, pool_style_over_depth=True)
                if isinstance(hf_output, tuple):
                    hf_output = hf_output[0]

            # Prepare for 2D PatchGAN if 3D
            real_disc = hf_target
            fake_disc = hf_output
            if real_disc.ndim == 5:
                real_disc, fake_disc = fold_depth_into_batch(real_disc, fake_disc)[0]

            pred_real = disc(real_disc)
            pred_fake = disc(fake_disc)

            loss_real = self._bce_loss(pred_real, torch.ones_like(pred_real))
            loss_fake = self._bce_loss(pred_fake, torch.zeros_like(pred_fake))
            d_loss = (loss_real + loss_fake) * 0.5

            return d_loss

        # Return OptimizationStepConfigs for the Trainer orchestrator
        step_configs = [
            {
                "optimizer": self.env.opt_g,
                "closure": gen_closure,
                "model": generator,
                "name": "generator",
            }
        ]

        # Add discriminator step if available
        if (
            hasattr(self.env, "discriminator")
            and self.env.discriminator is not None
            and hasattr(self.env, "opt_d")
            and self.env.opt_d is not None
        ):
            step_configs.append(
                {
                    "optimizer": self.env.opt_d,
                    "closure": disc_closure,
                    "model": self.env.discriminator,
                    "name": "discriminator",
                }
            )

        return step_configs

    @accepts_step_io
    def validation_step(
        self,
        batch: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validation step for guided SR.

        The central reference slices of each scan give its style code and are left out of
        every score and loss, so no scored slice's ground truth reaches the generator.

        Args:
            batch: Validation batch of whole ``[B, C, H, W, D]`` scans.
            **kwargs: Additional arguments.

        Returns:
            Dict of validation metrics over the other slices.

        Raises:
            ValueError: A side of the pair is missing, the volume has no depth axis, or the
                reference would cover the whole depth.
        """
        device = self.device
        generator = self.env.generator
        generator.eval()

        ulf_input = batch.get("input", batch.get("source"))
        hf_target = batch.get("target", batch.get("source_b"))

        if ulf_input is None or hf_target is None:
            msg = "Batch must contain paired ULF input and HF target"
            raise ValueError(msg)

        ulf_input = ulf_input.to(device, non_blocking=True)
        hf_target = hf_target.to(device, non_blocking=True)

        combined_input, slab = self._reference_feed(
            ulf_input, hf_target, self._validation_ref_mode
        )

        with torch.no_grad():
            # Only the scored slices are decoded; their reference channel is all zero.
            hf_output = self._decode_scan(
                generator, self._outside(combined_input, slab), combined_input[..., slab]
            )

        hf_output = self._to_4d(hf_output)
        hf_target = self._to_4d(self._outside(hf_target, slab))
        self._last_visual_pred, self._last_visual_target = hf_output, hf_target

        # Compute validation metrics via SSOT loss_computer
        env_losses = {}
        if self.env and hasattr(self.env, "losses"):
            env_losses = self.env.losses or {}

        loss_output = self.loss_computer.compute(
            pred=hf_output,
            target=hf_target,
            epoch=0,
            iteration=resolve_loop_iteration(self),
            losses_dict=env_losses,
        )
        # The core PSNR: per sample, on the contract-resolved range.
        psnr = shared_metric("psnr", hf_output.device)(hf_output, hf_target)

        return {
            "val_psnr": float(psnr),
            "val_loss": float(loss_output.total),
        }
