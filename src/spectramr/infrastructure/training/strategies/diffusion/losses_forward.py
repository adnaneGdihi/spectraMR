"""Forward stage of the training loss pass: input preparation, model call and output fix."""

import logging

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.diffusion.input_guidance import drop_condition

logger = logging.getLogger(__name__)


def forward_pass(self, ctx):
    epoch = ctx.epoch
    input_batch = ctx.input_batch
    kwargs = ctx.kwargs
    target_batch = ctx.target_batch
    current_step = kwargs.get("iteration", 0)

    # CRITICAL: Log shapes IMMEDIATELY to debug mismatch
    self.logging_service.log_debug(
        f"[DIFFUSION ENTRY Step {current_step}] input_batch.shape={input_batch.shape}, target_batch.shape={target_batch.shape}"
    )
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "[Diffusion._compute_losses_impl START] input_batch.shape=%s, target_batch.shape=%s",
            input_batch.shape,
            target_batch.shape,
        )

    # STEP 1: Prepare model input (normalization, timesteps, forward process)
    batch_size = target_batch.size(0)
    batch_data = kwargs.get("batch_data")

    (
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
    ) = self._prepare_diffusion_inputs(
        input_batch, target_batch, batch_size, current_step, epoch, batch_data
    )
    acquired_plane, self._acquired_plane = self._acquired_plane, None

    # STEP 1b: optional measurement conditioning. Standard image diffusion
    # denoises noisy(target) with NO measurement input, which admits a
    # measurement-independent solution (#20). When ``condition_on_input`` is
    # set, concat the (LR/ULF) input onto the noised target so the denoiser
    # is conditioned on the measurement. No-op when the flag is off.
    model_input = self._maybe_condition_on_input(
        model_input,
        input_batch=drop_condition(self, input_batch),
        noisy_images=noisy_images,
        is_cold_diffusion=is_cold_diffusion,
        is_latent_diffusion=is_latent_diffusion,
    )

    # STEP 2: Build generator kwargs (conditioning, masks, etc.)
    gen_kwargs = self._build_generator_kwargs(
        is_cold_diffusion=is_cold_diffusion,
        is_latent_diffusion=is_latent_diffusion,
        input_batch=input_batch,
        target_batch=target_batch,
        batch_data=batch_data,
        mask=mask,
        acquired=acquired_plane,
    )

    # STEP 3: Forward pass through generator
    predicted_output = self._forward_through_model(
        model_input=model_input,
        timesteps=timesteps,
        is_latent_diffusion=is_latent_diffusion,
        gen_kwargs=gen_kwargs,
        contrast_idx=contrast_idx,
    )

    # STEP 4: Extract and fix output shape.
    # For LDM the model output and the loss target both live in LATENT
    # space (Rombach et al., CVPR 2022, Eq. 3). Pass `noise` (the
    # latent-space ε that was injected during q_sample) as the target
    # so the channel-matching guard inside _extract_and_fix_output
    # aligns dimensions in latent space rather than truncating the
    # latent-channel axis to match the (different-shape) image-space
    # target. Without this, hr_fakes [B, latent_C, H', W'] is silently
    # truncated to [B, image_C, H', W'] and the downstream override at
    # STEP 4b mismatches against the image-space target — the May 2026
    # exp_32b ``hr_fakes [2,1,32,32] vs target [2,1,256,256]`` regression.
    _eafo_target = noise if (is_latent_diffusion and noise is not None) else target_batch
    hr_fakes_for_loss, target_for_loss = self._extract_and_fix_output(
        predicted_output=predicted_output,
        target_batch=_eafo_target,
        scale=scale,
        input_batch=input_batch,  # Pass input_batch (original undersampled k-space) for DC layer
        is_cold_diffusion=is_cold_diffusion,
        mask=mask,
    )

    # STEP 4b: LDM ε-prediction loss target override
    # For Latent Diffusion Models, the denoise_net output is a noise
    # prediction ε̂ in latent space.  The correct training objective is
    #   L = ||ε̂ − ε||²   (Rombach et al., CVPR 2022, Eq. 3)  # noqa: RUF003
    # where ε is the Gaussian noise added during q_sample.
    # The default target_for_loss from _extract_and_fix_output is
    # the pixel-space ground truth, which is dimensionally wrong.
    if is_latent_diffusion and noise is not None:
        target_for_loss = noise
        self.logging_service.log_debug(
            f"[LDM] Using noise tensor as loss target. "
            f"pred_shape={hr_fakes_for_loss.shape}, noise_shape={noise.shape}"
        )

    # STEP 5: Validate shape compatibility (CRITICAL DEBUG)
    if hr_fakes_for_loss.shape != target_for_loss.shape:
        # F-SHAPE-MISMATCH-RATELIMIT / 2026-05-20 — the auto-squeeze
        # below recovers from common 5D↔4D singleton-dim
        # discrepancies and is deterministic for the
        # ``[B, C, 1, H, W]`` case (the dominant smoke fingerprint
        # for older logs). Rate-limit the warning to one
        # notification per strategy instance so it remains
        # diagnosable without spamming the train log on every step
        # (6+ identical lines per epoch in smoke 20260516).
        if not getattr(self, "_warned_shape_mismatch", False):
            logger.warning(
                f"Shape mismatch! hr_fakes={hr_fakes_for_loss.shape} (complex={torch.is_complex(hr_fakes_for_loss)}), "
                f"target={target_for_loss.shape} (complex={torch.is_complex(target_for_loss)}) "
                f"— attempting deterministic squeeze (warning suppressed for further occurrences)"
            )
            self._warned_shape_mismatch = True
        if target_for_loss.ndim == 5 and hr_fakes_for_loss.ndim == 4:
            if target_for_loss.shape[-1] == 1:
                target_for_loss = target_for_loss.squeeze(-1)
        elif hr_fakes_for_loss.ndim == 5 and target_for_loss.ndim == 4:
            # Model returned 5D output [B, C, D, H, W] but target is 4D [B, C, H, W]
            # First try: squeeze trailing singleton dims
            while hr_fakes_for_loss.ndim > 4 and hr_fakes_for_loss.shape[-1] == 1:
                hr_fakes_for_loss = hr_fakes_for_loss.squeeze(-1)
            # If still 5D, try squeezing dim 2 if it's singleton
            if hr_fakes_for_loss.ndim == 5 and hr_fakes_for_loss.shape[2] == 1:
                hr_fakes_for_loss = hr_fakes_for_loss.squeeze(2)
            # Squeeze complex dim: [B, D1, D2, H, W] -> [B, D1*D2, H, W]
            if hr_fakes_for_loss.ndim == 5:
                B, D1, D2, H, W = hr_fakes_for_loss.shape  # noqa: N806
                hr_fakes_for_loss = hr_fakes_for_loss.reshape(B, D1 * D2, H, W)
            elif (
                hr_fakes_for_loss.ndim == 5 and hr_fakes_for_loss.numel() == target_for_loss.numel()
            ):
                hr_fakes_for_loss = hr_fakes_for_loss.reshape(target_for_loss.shape)
            elif hr_fakes_for_loss.ndim == 5:
                logger.error(
                    f"Cannot resolve 5D->4D mismatch: hr_fakes {hr_fakes_for_loss.shape} vs target {target_for_loss.shape}"
                )
                raise ValueError(
                    f"Tensor shape mismatch cannot be resolved: "
                    f"hr_fakes {hr_fakes_for_loss.shape} vs target {target_for_loss.shape}"
                )
        elif hr_fakes_for_loss.numel() == target_for_loss.numel():
            target_for_loss = target_for_loss.reshape(hr_fakes_for_loss.shape)
        else:
            logger.error(
                f"Cannot reshape: {hr_fakes_for_loss.numel()} vs {target_for_loss.numel()} elements. "
                f"hr_fakes dtype={hr_fakes_for_loss.dtype}, target dtype={target_for_loss.dtype}"
            )
            raise ValueError(
                f"Tensor shape mismatch cannot be resolved: "
                f"hr_fakes {hr_fakes_for_loss.shape} vs target {target_for_loss.shape}"
            )
    else:
        pass

    # Log scale normalization effect
    if scale is not None:
        pass

    # STEP 5b: pixel-space ε-prediction (training.diffusion.prediction_type: epsilon).
    # The network output is ε̂. The image terms and data consistency score the
    # x0 it implies, and the diffusion term regresses ε̂ onto the injected noise.
    diffusion_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    # A latent model with an image-space head (#1066): the latent ε̂ trains the
    # diffusion term; the decoded, refined x0 is what the image terms score.
    refine = getattr(unwrap_model(self.generator_model), "decode_and_refine", None)
    if is_latent_diffusion and noise is not None and refine is not None:
        diffusion_pair = (hr_fakes_for_loss, noise)
        latent_x0 = self.scheduler.predict_x0_from_eps(noisy_images, timesteps, hr_fakes_for_loss)
        hr_fakes_for_loss = refine(latent_x0, contrast_idx)
        target_for_loss = target_batch
    if self._pixel_epsilon is True:
        if noise is None or torch.is_complex(hr_fakes_for_loss) or torch.is_complex(noise):
            raise ConfigurationError(
                "prediction_type='epsilon' on the pixel path needs an additive real-valued "
                "Gaussian forward process; this step produced none (a masking/degradation "
                f"forward, or complex data: noise={None if noise is None else noise.dtype}). "
                "Remove the epsilon declaration or change the arm."
            )
        if noise.shape != hr_fakes_for_loss.shape:
            raise ValueError(
                f"ε-prediction shape mismatch: ε̂ {tuple(hr_fakes_for_loss.shape)} vs "
                f"injected noise {tuple(noise.shape)}."
            )
        diffusion_pair = (hr_fakes_for_loss, noise)
        hr_fakes_for_loss = self.scheduler.predict_x0_from_eps(
            noisy_images, timesteps, hr_fakes_for_loss
        )

    # STEP 6: Debug logging and anomaly detection (reads the live iteration
    # from self.loop_state, WS-3 PR-3 — no longer threaded as current_step).
    self._compute_and_log_debug_info(
        hr_fakes_for_loss=hr_fakes_for_loss,
        target_for_loss=target_for_loss,
        input_batch=input_batch,
        model_input=model_input,
        mask=mask,
        acquired=acquired_plane,
    )
    ctx.acquired_plane = acquired_plane
    ctx.batch_data = batch_data
    ctx.contrast_idx = contrast_idx
    ctx.current_step = current_step
    ctx.diffusion_pair = diffusion_pair
    ctx.hr_fakes_for_loss = hr_fakes_for_loss
    ctx.input_batch = input_batch
    ctx.is_cold_diffusion = is_cold_diffusion
    ctx.is_latent_diffusion = is_latent_diffusion
    ctx.mask = mask
    ctx.model_input = model_input
    ctx.noise = noise
    ctx.noisy_images = noisy_images
    ctx.predicted_output = predicted_output
    ctx.scale = scale
    ctx.target_batch = target_batch
    ctx.target_for_loss = target_for_loss
    ctx.timesteps = timesteps
