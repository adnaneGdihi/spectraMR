"""Guided Super-Resolution Training Strategy.

Reference-guided ULF-to-HF volumetric enhancement strategy. The model receives:
- Full ULF volume (low-field, noisy, low-contrast) → anatomical content
- Partial HF reference (a single slice or small slab from a real HF scan of
  the SAME subject) → quality/contrast exemplar

The output is a full HF-quality volume preserving the contrast of the ULF input.

During training, the partial HF reference is randomly sampled from the paired
ground truth. During inference, the actual partial HF acquisition is provided.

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
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.evaluation_metrics import PSNR
from spectramr.core.volume_layout import fold_depth_into_batch
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import accepts_step_io
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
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
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers import UnifiedReconstructionLossComputer

logger = logging.getLogger(__name__)


class GuidedSuperResolutionStrategy(BaseTrainingStrategy, ReconstructionMixin, AdversarialMixin):
    """Reference-guided ULF-to-HF super-resolution training strategy.

    Training loop:
        1. Sample paired (ULF_full, HF_full) from dataset
        2. Randomly extract K contiguous slices from HF_full as reference
        3. Content = ContentEncoder(ULF_full)
        4. Style = StyleEncoder(HF_reference)
        5. Output = Generator(Content, Style)
        6. Loss = Reconstruction(Output, HF_full) + Adversarial + Reference consistency

    Inference:
        Content from ULF input + Style from actual partial HF scan → full HF volume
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

        logger.info(
            "GuidedSR setup: ref_mode=%s, ref_slab_size=%d, "
            "λ_recon=%.1f, λ_adv=%.1f, λ_ref=%.1f, λ_content=%.1f",
            self._ref_mode,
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
        return extra

    @staticmethod
    def _to_4d(x: torch.Tensor) -> torch.Tensor:
        """Project a (possibly 5-D) volume to ``[B, C, H, W]`` for 2-D losses.

        ``SSIMLoss``/``HFENLoss`` are 2-D image losses (``B, C, H, W = x.shape``
        in ``HFENLoss.forward``), so a 5-D ``[B, C, H, W, D]`` volume is folded
        depth-into-batch (the same projection the 2-D PatchGAN path uses). 4-D
        tensors pass through unchanged.
        """
        return fold_depth_into_batch(x)[0][0]

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Not called directly — GuidedSuperResolutionStrategy overrides train_step().

        Returns an empty dict to satisfy the base class contract without crashing.
        All loss computation is handled inline within :meth:`train_step`.
        """
        return {}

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

        # Extract partial HF reference from ground truth (training simulation)
        hf_reference, ref_start = self._extract_reference(hf_target, mode=self._ref_mode)

        # Build combined input: ULF + zero-padded HF reference
        combined_input = self._build_reference_input(ulf_input, hf_reference, ref_start)

        # Generator forward pass
        def gen_closure() -> torch.Tensor:

            # Generate HF output from combined input
            hf_output = generator(combined_input)
            # Handle tuple output from models like DisentangledMRI (output, mu, logvar)
            if isinstance(hf_output, tuple):
                hf_output = hf_output[0]

            losses = {}

            # 1. Reconstruction loss via SSOT loss_computer
            env_losses = {}
            if self.env and hasattr(self.env, "losses"):
                env_losses = self.env.losses or {}

            loss_output = self.loss_computer.compute(
                pred=hf_output,
                target=hf_target,
                epoch=epoch,
                iteration=resolve_loop_iteration(self),
                losses_dict=env_losses,
            )
            # Only the SCALED aggregate enters the summed loss. ``loss_output``
            # components are *detached* logging values (LossOutput contract) and
            # ``loss_output.total == Σ weight·component`` — re-adding the
            # components here previously double-counted the reconstruction
            # energy in ``total``.
            losses["recon"] = loss_output.total * self._lambda_recon

            # 2. SSIM-based structural loss (module built once on-device in
            #    _setup_strategy_specific_components). 2-D loss → project 5-D
            #    volumes to [B*D, C, H, W]. No try/except: a genuine failure
            #    must surface, not be silently dropped (pitfall #10).
            losses["ssim"] = self._ssim_loss(self._to_4d(hf_output), self._to_4d(hf_target)) * 2.0

            # 3. HFEN (High Frequency Error Norm) for edge preservation
            losses["hfen"] = self._hfen_loss(self._to_4d(hf_output), self._to_4d(hf_target)) * 2.0

            # 4. Reference consistency via SSOT registry loss
            ref_slice_output = hf_output[..., ref_start : ref_start + hf_reference.shape[-1]]
            ref_loss = self._ref_criterion(ref_slice_output, hf_reference)
            losses["ref_consistency"] = ref_loss * self._lambda_ref_consistency

            # 5. Content preservation via SSOT registry loss
            ulf_sim = F.interpolate(
                hf_output, size=ulf_input.shape[2:], mode="trilinear", align_corners=False
            )
            content_loss = self._content_criterion(ulf_sim, ulf_input)
            losses["content_preserve"] = content_loss * self._lambda_content_preservation

            # 6. Adversarial loss (PatchGAN)
            if hasattr(self.env, "discriminator") and self.env.discriminator is not None:
                disc = self.env.discriminator
                # Else accumulated generator gradients reach the critic's update.
                set_critic_trainable(disc, False)
                pred_fake = disc(fold_depth_into_batch(hf_output)[0][0])
                adv_loss = self._bce_loss(pred_fake, torch.ones_like(pred_fake))
                losses["adv_gen"] = adv_loss * self._lambda_adv

            total = sum(losses.values())

            # A non-finite total is left to the executor's pre-backward guard, the
            # one owner of that rule; a second check here raised under AMP too,
            # where the GradScaler is meant to skip the step (#1471).
            return total

        # Discriminator step (if available)
        def disc_closure() -> torch.Tensor:
            if not hasattr(self.env, "discriminator") or self.env.discriminator is None:
                return torch.tensor(0.0, device=device)
            if not hasattr(self.env, "opt_d") or self.env.opt_d is None:
                return torch.tensor(0.0, device=device)
            disc = self.env.discriminator
            set_critic_trainable(disc, True)

            with torch.no_grad():
                hf_output = generator(combined_input)
                if isinstance(hf_output, tuple):
                    hf_output = hf_output[0]
                hf_output = hf_output.detach()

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

        The reference channel is all zeros: the HF ground truth must not reach the
        generator input, or val_psnr measures a leak.

        Args:
            batch: Validation batch.
            **kwargs: Additional arguments.

        Returns:
            Dict of validation metrics.
        """
        device = self.device
        generator = self.env.generator
        generator.eval()

        ulf_input = batch.get("input", batch.get("source"))
        hf_target = batch.get("target", batch.get("source_b"))

        if ulf_input is None or hf_target is None:
            return {}

        ulf_input = ulf_input.to(device, non_blocking=True)
        hf_target = hf_target.to(device, non_blocking=True)

        combined_input = torch.cat([ulf_input, torch.zeros_like(ulf_input)], dim=1)

        with torch.no_grad():
            hf_output = generator(combined_input)
            if isinstance(hf_output, tuple):
                hf_output = hf_output[0]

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
        # The core PSNR (per-sample, contract-resolved range) keeps experiment_53 comparable.
        psnr = PSNR(device=hf_output.device).compute_metric(hf_output, hf_target)

        return {
            "val_psnr": float(psnr),
            "val_loss": float(loss_output.total),
        }
