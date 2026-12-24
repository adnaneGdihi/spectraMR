"""Disentangled Diffusion Training Strategy.

Image-space DDPM training (epsilon prediction, linear beta schedule). The registered
generator emits as many channels as it takes, so it has no tissue maps: a declared
``lambda_bloch_dc > 0`` raises instead of running a Bloch term on an image.

Validation noises the prepared input to the middle of the schedule, denoises it with a DDIM
chain of ``validation.sampling.steps`` steps and scores the result against that input, the
tensor training fits.
"""

from __future__ import annotations

import logging
from itertools import pairwise
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import batch_side_fields
from spectramr.infrastructure.distributed.owned_modules import OWNED_CALL
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import accepts_step_io
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy, LossResult
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.strategy_settings import strategy_block
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.diffusion.reverse_path import resolve_reverse_steps
from spectramr.models.losses.computers import UnifiedReconstructionLossComputer
from spectramr.models.losses.registry import create_loss

logger = logging.getLogger(__name__)


class DisentangledDiffusionStrategy(BaseTrainingStrategy):
    """Training strategy for tissue-space diffusion models.

    Combines DDPM noise prediction with Bloch equation physics constraints.
    Operates purely in tissue parameter space without requiring a VAE.

    Debug-snapshot contract (CLAUDE.md non-negotiable 14): the model is fed
    ``x_t``, a noised copy of the prepared input, so ``first_steps/input_prepared``
    is NOT the model input. The class says so and emits the real one under
    ``diffusion_step`` (cohort review 2026-09-02, T0.8).
    """

    capabilities = StrategyCapabilities(
        paradigm="diffusion",
        # Both are read off the total configured loss, not the registered mse/psnr.
        emitted_metrics=frozenset({"val_mse", "val_psnr"}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "It samples tissue maps with the generator's own DDPM loop and renders a "
        "contrast from the batch's protocol; no inference strategy runs that."
    )

    # parallel_compat: With lambda_bloch_dc > 0 the training loss calls generator.bloch outside
    # the wrapped forward, which the call declaration refuses under ddp. ddpm_sample runs only
    # in validation, where nothing is reduced; FSDP would read a shard there, so no "sharded".
    parallel_compat = frozenset({"replicated"})

    #: The ``training.<block>`` this strategy reads its loss weights from.
    settings_block: ClassVar[str] = "disentangled_diffusion"

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        bloch = strategy_block(config, "disentangled_diffusion").lambda_bloch_dc > 0
        own = (("generator.bloch", OWNED_CALL),) if bloch else ()
        return (*super().owned_module_declarations(config), *own)

    def _setup_strategy_specific_components(self) -> None:
        """Initialize Bloch layer and loss tracking."""
        super()._setup_strategy_specific_components()

        # SSOT: Loss computer for noise prediction and reconstruction
        self.loss_computer = UnifiedReconstructionLossComputer(
            config=self.config, device=self.device
        )
        block = strategy_block(self.config, "disentangled_diffusion")
        self._noise_criterion = create_loss("l2", reduction=block.noise_reduction)

        # Loss weights from config
        self._lambda_noise = block.lambda_noise
        self._lambda_bloch_dc = block.lambda_bloch_dc
        if self._lambda_bloch_dc > 0:
            msg = (
                f"lambda_bloch_dc={self._lambda_bloch_dc} needs tissue maps (PD, T1, T2) but "
                "the generator is an image-space denoiser with out_channels == in_channels; "
                "set training.disentangled_diffusion.lambda_bloch_dc: 0 or provide a tissue-map generator."
            )
            raise ValueError(msg)

        logger.info(
            "DisentangledDiffusion setup: noise=%.2f noise_reduction=%s",
            self._lambda_noise,
            block.noise_reduction,
        )

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute losses satisfying the Template Method of BaseTrainingStrategy.

        Delegates to the existing compute_generator_loss logic.
        """
        batch = batch_side_fields(kwargs.pop("batch", None))
        if "input" not in batch:
            batch["input"] = input_batch
        if "target" not in batch:
            batch["target"] = target_batch

        # Remove 'batch_data' to avoid forwarding duplicate keys
        kwargs.pop("batch_data", None)

        loss_result = self.compute_generator_loss(batch, **kwargs)
        losses = loss_result.losses
        if loss_result.g_total_loss is not None:
            losses["g_total_loss"] = loss_result.g_total_loss
        return losses

    def _schedule(self, n_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Linear-beta DDPM schedule (betas, alphas, alphas_cumprod), shared by train and val."""
        cached = getattr(self, "_ddpm_schedule", None)
        if cached is None or cached[0].shape[0] != n_steps:
            betas = torch.linspace(1e-4, 0.02, n_steps, device=self.device)
            alphas = 1.0 - betas
            cached = (betas, alphas, torch.cumprod(alphas, dim=0))
            self._ddpm_schedule = cached
        return cached

    def compute_generator_loss(self, batch: dict[str, Any], **kwargs: Any) -> LossResult:
        """Compute diffusion training loss.

        Implements standard DDPM noise-prediction training:
          1. Sample noise ε ~ N(0, I)
          2. Compute noisy input x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
          3. Predict noise: ε_pred = generator(x_t, timesteps=t)
          4. Loss = MSE(ε_pred, ε)

        Args:
            batch: Training batch with input images and metadata.
            **kwargs: Additional arguments.

        Returns:
            LossResult with the noise prediction loss.
        """
        device = self.device
        generator = self.env.generator

        # Extract input image (this is x_0)
        x = batch.get("input", batch.get("source"))
        if x is None:
            msg = "Batch must contain 'input' or 'source' key"
            raise ValueError(msg)
        x = x.to(device, non_blocking=True)

        # Sample random timesteps
        B = x.shape[0]
        n_steps = unwrap_model(generator).n_steps
        t = torch.randint(0, n_steps, (B,), device=device)

        alpha_cumprod_t = self._schedule(n_steps)[2][t][:, None, None, None]

        # Step 1: Sample noise
        noise = torch.randn_like(x)

        # Step 2: Create noisy input x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
        x_noisy = alpha_cumprod_t.sqrt() * x + (1.0 - alpha_cumprod_t).sqrt() * noise

        # Step 3: Predict noise via generator. Declare the tensor the model is
        # ACTUALLY fed (a dict-of-references stash; the snapshot service owns
        # enabled / interval / budget).
        self._declare_model_input(
            {"x_noisy": x_noisy, "timesteps": t}, extra={"model_input_key": "x_noisy"}
        )
        noise_pred = generator(x_noisy, timesteps=t)

        # Step 4: Primary loss — noise prediction via SSOT
        loss_noise = self._noise_criterion(noise_pred, noise)
        losses = {"noise_mse": loss_noise * self._lambda_noise}
        total = loss_noise * self._lambda_noise

        return LossResult(
            losses=losses,
            g_total_loss=total,
            metrics={
                # A 0-d tensor, not ``.item()``: the training loop fuses scalar
                # tensors into one host transfer per log step (non-negotiable 9).
                "noise_mse": loss_noise.detach(),
            },
        )

    def compute_discriminator_loss(self, batch: dict[str, Any], **kwargs: Any) -> LossResult:
        """No discriminator for diffusion models.

        Returns zero loss.
        """
        return LossResult(
            losses={},
            g_total_loss=torch.tensor(0.0, device=self.device),
        )

    @accepts_step_io
    def validation_step(
        self,
        batch: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validation step: denoise the mid-schedule-noised input and score it against that input.

        Args:
            batch: Validation batch.
            **kwargs: Additional arguments.

        Returns:
            Dict of validation metrics.
        """
        generator = self.env.generator
        generator.eval()

        x = batch.get("input", batch.get("source"))
        if x is None:
            return {}
        x = validation_prepared_input(self, x.to(self.device, non_blocking=True))

        # Reads the inner module: a DDP wrapper hides n_steps/out_channels, and no step follows.
        inner = unwrap_model(generator)
        n_steps = inner.n_steps
        _, _, alphas_cumprod = self._schedule(n_steps)
        val = getattr(self.config, "validation", None)
        t0 = n_steps // 2
        steps = resolve_reverse_steps(val.sampling.steps if val is not None else None, None, t0)
        grid = torch.linspace(t0, 0, (t0 if steps is None else max(1, steps)) + 1)
        grid = grid.round().long().tolist()
        # The start noise is pinned per batch, so repeated passes agree.
        with fixed_validation_draws(x.device, kwargs.get("batch_idx", 0)), torch.no_grad():
            if inner.out_channels != x.shape[1]:
                msg = f"Sampled channels {inner.out_channels} != input channels {x.shape[1]}."
                raise ValueError(msg)
            ab0 = alphas_cumprod[t0]
            synth = ab0.sqrt() * x + (1.0 - ab0).sqrt() * torch.randn_like(x)
            for step, prev in pairwise(grid):
                t = torch.full((x.shape[0],), step, device=self.device, dtype=torch.long)
                eps = inner(synth, timesteps=t)
                ab = alphas_cumprod[step]
                ab_prev = alphas_cumprod[prev] if prev > 0 else torch.ones_like(ab)
                x0_hat = (synth - (1.0 - ab).sqrt() * eps) / ab.sqrt()
                synth = ab_prev.sqrt() * x0_hat + (1.0 - ab_prev).sqrt() * eps
        target = x

        # Compute metrics via SSOT loss computer
        env_losses = self.env.losses if self.env and hasattr(self.env, "losses") else {}
        loss_output = self.loss_computer.compute(
            pred=synth,
            target=target,
            epoch=0,
            iteration=resolve_loop_iteration(self),
            losses_dict=env_losses,
        )
        mse = loss_output.total.item()
        psnr = -10 * torch.log10(torch.tensor(mse + 1e-10)).item()

        return {"val_mse": mse, "val_psnr": psnr}
