"""DiffusionInputPreparer: model-input preparation of DiffusionTrainingStrategy."""

import logging
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.infrastructure.training.strategies.diffusion.inputs_declare import (
    declare_model_input,
)
from spectramr.infrastructure.training.strategies.diffusion.inputs_forward import (
    timesteps_and_forward_process,
)
from spectramr.infrastructure.training.strategies.diffusion.inputs_normalize import (
    normalize_cold_kspace,
)
from spectramr.infrastructure.training.strategies.diffusion.inputs_shape import (
    flatten_and_log_shapes,
)
from spectramr.infrastructure.training.strategies.diffusion.inputs_smaps import resolve_smaps
from spectramr.models.diffusion.reverse_path import takes_coil_maps

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class InputPrepContext:
    b: Any = None
    batch_data: Any = None
    batch_size: Any = None
    c: Any = None
    contrast_idx: Any = None
    current_step: Any = None
    gen: Any = None
    h: Any = None
    input_batch: Any = None
    is_cold_diffusion: Any = None
    is_latent_diffusion: Any = None
    mask: Any = None
    model_input: Any = None
    noise: Any = None
    noisy_images: Any = None
    scale: Any = None
    should_flatten_5d: Any = None
    should_log: Any = None
    target_batch: Any = None
    timesteps: Any = None
    w: Any = None


class DiffusionInputPreparer:
    def __init__(self, host) -> None:
        self.host = host

    def run(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_size: int,
        current_step: int,
        epoch: int,
        batch_data: Any,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        return _run(
            self.host, input_batch, target_batch, batch_size, current_step, epoch, batch_data
        )


def _run(
    self,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    batch_size: int,
    current_step: int,
    epoch: int,
    batch_data: Any,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    bool,
    bool,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    # ✅ SSOT: Log input shapes at function entry to detect data loader issues
    # CRITICAL DEBUG: Always log first 5 steps to see where size mismatch happens
    if current_step <= 5:
        logger.debug(
            f"[Diffusion._prepare_diffusion_inputs] ENTRY Step {current_step} shapes: "
            f"input_batch={input_batch.shape}, target_batch={target_batch.shape}, "
            f"batch_size={batch_size}"
        )
        if hasattr(self, "logging_service"):
            self.logging_service.log_debug(
                f"[ENTRY Step {current_step}] input={input_batch.shape}, target={target_batch.shape}"
            )

    scale = None
    mask = None
    timesteps = None
    # Per-step stash for the null-band terms; cleared here so a step whose
    # branch never derives it cannot inherit the previous step's plane.
    self._acquired_plane = None

    # Contrast conditioning for BOTH the generator and (via
    # ``_critic_conditioning``) the discriminator. One owner, one guard --
    # see ``_contrast_idx_from_batch`` for why the ``isinstance(..., dict)``
    # this replaces read every real batch as carrying no contrast.
    contrast_idx = self._contrast_idx_from_batch(batch_data, target_batch.device)

    # Log batch info if needed
    should_log = current_step % self._cached_log_interval == 0
    if should_log:
        logger.debug(
            "[Step %d][Epoch %d] Batch: %s",
            current_step,
            epoch,
            type(batch_data).__name__,
        )

    ctx = InputPrepContext()
    ctx.batch_data = batch_data
    ctx.current_step = current_step
    ctx.input_batch = input_batch
    ctx.scale = scale
    ctx.target_batch = target_batch
    normalize_cold_kspace(self, ctx)
    input_batch = ctx.input_batch
    scale = ctx.scale
    target_batch = ctx.target_batch

    ctx.batch_data = batch_data
    ctx.batch_size = batch_size
    ctx.contrast_idx = contrast_idx
    ctx.current_step = current_step
    ctx.input_batch = input_batch
    ctx.scale = scale
    ctx.should_log = should_log
    ctx.target_batch = target_batch
    flatten_and_log_shapes(self, ctx)
    batch_size = ctx.batch_size
    contrast_idx = ctx.contrast_idx
    input_batch = ctx.input_batch
    scale = ctx.scale
    target_batch = ctx.target_batch

    ctx.batch_data = batch_data
    ctx.batch_size = batch_size
    ctx.current_step = current_step
    ctx.input_batch = input_batch
    ctx.mask = mask
    ctx.target_batch = target_batch
    ctx.timesteps = timesteps
    timesteps_and_forward_process(self, ctx)
    is_cold_diffusion = ctx.is_cold_diffusion
    is_latent_diffusion = ctx.is_latent_diffusion
    mask = ctx.mask
    model_input = ctx.model_input
    noise = ctx.noise
    noisy_images = ctx.noisy_images
    timesteps = ctx.timesteps

    # Handle k-space cold diffusion conditioning
    if takes_coil_maps(self.config.model.model_type):
        # [PHYSICS INTEGRATION] Explicitly embed physical geometry via coil sensitivity maps.
        # Try all key names that M4Raw / TorchIO collation pipelines may use.
        ctx.batch_data = batch_data
        ctx.input_batch = input_batch
        ctx.target_batch = target_batch
        resolve_smaps(self, ctx)
        model_input = ctx.model_input
        ctx.current_step = current_step
        ctx.mask = mask
        ctx.target_batch = target_batch
        declare_model_input(self, ctx)

    return (
        input_batch,
        target_batch,
        model_input,
        noisy_images,
        timesteps,
        is_cold_diffusion,
        is_latent_diffusion,
        mask,
        scale,
        contrast_idx,
        noise,
    )
