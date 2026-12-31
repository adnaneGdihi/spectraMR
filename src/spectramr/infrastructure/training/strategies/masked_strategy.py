"""Masked Pretraining Strategy
===========================

Training strategy for Experiment 5.2: Foundation Model Pre-training.
Implements Masked Image Modeling (MIM) in image or k-space.
"""

import logging
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.patch_masking import create_patch_mask
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.rng_streams import validation_sample_generators
from spectramr.models.losses.elementary import shared_loss

from .engine import DeclaredLossComputer, LossTerm, PreparedInputs, StepContext
from .engine.inline_objective import InlineObjectiveMixin, declared_losses
from .engine.terms import Term

logger = logging.getLogger(__name__)


class MaskedPretrainingStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Training strategy for Masked Image Modeling (MIM) pretraining.

    Implements self-supervised pretraining via masked image/k-space reconstruction.
    Masks patches and trains model to predict missing regions, learning rich
    anatomical representations without paired supervision.

    ## Core Concept

    **Objective**: Mask random 50% of image patches, train model to predict masked
    content using visible context. Encourages learning of robust spatial features
    and anatomical structure understanding.

    **Key Insight**: Predicting pixels is easier than learning semantics, but forces
    model to capture fine-grained spatial relationships essential for reconstruction.

    ## Pre-training Process

    1. **Masking**: Random masking of image patches (50% by default)
       - Each patch: 16×16 pixels (typical)
       - Masking ratio: Configurable (default 0.5)
       - Masking strategy: Random per-patch masking

    2. **Forward Pass**: Model processes masked image
       - Encoder sees visible patches + mask tokens
       - Decoder predicts all patches (including visible as auxiliary signal)
       - Loss computed only on masked regions

    3. **Reconstruction Loss**: Per-patch L2/L1 loss
       - Target: Original pixel values in masked patches
       - Reconstruction quality measured by PSNR/SSIM

    4. **Fine-tuning Transfer**: Representations transfer to downstream tasks
       - Freeze encoder, train task-specific decoder
       - Typically achieves 10-20% better performance than random init

    ## Variants & Domain Adaptation

    **Image-Space MIM**:
    - Mask patches in spatial domain
    - Predicts RGB/grayscale pixel values
    - Preserves spatial locality of missing patches

    **K-Space MIM** (MRI-specific):
    - Mask k-space frequency patterns (cartesian/radial)
    - Predicts complex k-space coefficients
    - Captures both magnitude and phase information
    - More aligned with MRI physics than image-space

    ## Configuration

    - `training.training_mode`: 'masked' or 'reconstruction'
    - `training.masked.mask_ratio`: Fraction masked (0.5 = 50%)
    - `training.masked.patch_size`: Patch dimensions (16, 32, etc.)
    - `training.masked.masking_strategy`: 'random', 'block', 'non_overlapping'
    - `objectives.reconstruction.lambda_l1`: Reconstruction weight

    ## Loss Components

    - **Masked Region Loss**: L1/L2 on predicted masked patches (primary)
    - **Reconstruction Loss**: Full image L1/L2 (optional auxiliary)
    - **Perceptual Loss**: VGG-based feature matching (optional)
    - **Frequency Loss**: K-space consistency (for k-space MIM)

    ## Key Features

    - **Patch-Based Masking**: Independent per-patch masking enables efficient batching
    - **Asymmetric Encoder-Decoder**: Lightweight encoder, heavy decoder (Vision Transformer style)
    - **Efficient Implementation**: Uses mask tokens instead of zeros (reduces information leakage)
    - **Curriculum Learning**: Optional gradual mask ratio increase

    ## Pretraining Benefits

    ✅ **Self-Supervised**: No labels required, uses raw image structure
    ✅ **Transferable**: Representations benefit diverse downstream tasks
    ✅ **Robust**: Learns denoising and inpainting-like skills
    ✅ **Scalable**: Works with unlabeled data (large image databases)
    ✅ **Interpretable**: Visualization shows learned patch patterns

    ## Fine-tuning Strategy

    1. **Feature Extraction**: Use pre-trained encoder for downstream task
    2. **Task Head**: Either:
       - Train lightweight decoder for specific task
       - Train classifier on encoded features
    3. **Warmup**: Keep encoder frozen for 1-2 epochs, then unfreeze for full fine-tuning
    4. **Learning Rate**: Use lower LR for pre-trained blocks

    Attributes:
        state: TrainingState with generator supporting mask input
        loss_computer: UnifiedReconstructionLossComputer for reconstruction
        mask_ratio: Fraction of patches to mask (default 0.5)
        patch_size: Size of patches (e.g., 16 for 16×16 pixels)
        patch_mask: Cached patch mask tensor for current batch
        device: Computation device (CUDA/CPU)

    References:
        - He et al. (2022): Masked Autoencoders Are Scalable Vision Learners (MAE)
        - Baevski et al. (2023): Data2vec: A General Framework for Self-supervised Learning
    """

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="masked",
        workflows=None,
        lifecycle_stage=LifecycleStage.PRETRAIN,
    )

    #: Loss ownership: the MAE computer scores l1/l2 inline at their table weights and
    #: every other declared image loss from the builder's modules (route 4).
    inline_losses: ClassVar[frozenset[str]] = frozenset({"l1", "l2"})
    folds_image_losses: ClassVar[bool] = True
    validation_forward_takes_batch_data: ClassVar[bool] = True

    def __init__(
        self,
        env=None,
        mask_ratio: float = 0.5,
        patch_size: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, **kwargs)
        self.mask_ratio = mask_ratio
        self.patch_size = patch_size

    def _create_patch_mask(self, B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        """``[B, 1, H, W]`` boolean patch mask (True = masked), from the shared owner."""
        return create_patch_mask(B, H, W, self.patch_size, self.mask_ratio, device)

    def _validation_forward(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any], **kwargs: Any
    ) -> torch.Tensor:
        """Validate on the masked input the model trains on; each sample's mask is keyed by its slice."""
        b, _, h, w = input_batch.shape
        streams = validation_sample_generators("masked", kwargs.get("batch_data"), b)
        mask = create_patch_mask(
            b, h, w, self.patch_size, self.mask_ratio, input_batch.device, sample_generators=streams
        )
        input_batch = input_batch.masked_fill(mask, 0.5)
        return super()._validation_forward(input_batch, batch_context, **kwargs)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """Monitoring only: the configured losses come from the MAE loss computer."""
        return (
            Term("masked_mse", self._masked_mse, None),
            Term("mask_ratio", lambda ctx: ctx.prepared.batch_context["mask"].float().mean(), None),
        )

    @staticmethod
    def _masked_mse(ctx: StepContext) -> torch.Tensor:
        """Squared error over the masked patches; 0 when none is masked."""
        weight = ctx.prepared.batch_context["mask"].expand_as(ctx.step.input_batch).float()
        error = shared_loss("l2")(ctx.graded.pred.detach() * weight, ctx.target * weight)
        return error / weight.mean().clamp_min(1.0 / weight.numel())

    def _step_computer(
        self, terms: tuple[LossTerm, ...]
    ) -> tuple[DeclaredLossComputer, dict[str, Any]]:
        if getattr(self, "loss_computer", None) is None:
            from spectramr.models.losses.computers import UnifiedMAELossComputer

            self.loss_computer = UnifiedMAELossComputer(config=self.config, device=self.device)
        return self.loss_computer, declared_losses(self)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        x = step.input_batch
        b, c, h, w = x.shape
        mask = self._create_patch_mask(b, h, w, x.device)
        # A small random value stands in for the mask token.
        mask_token = 0.5 + 0.1 * torch.randn(b, c, 1, 1, device=x.device)
        masked_input = x * (~mask).float() + mask_token * mask.float()
        return PreparedInputs(
            masked_input, batch_context={"target": step.target_batch, "mask": mask}
        )
