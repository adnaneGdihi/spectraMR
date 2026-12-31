"""Timestep draw and forward-process stage of the model-input preparation."""

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.diffusion.input_guidance import forward_noise_law


def timesteps_and_forward_process(self, ctx):
    batch_data = ctx.batch_data
    batch_size = ctx.batch_size
    current_step = ctx.current_step
    gen = ctx.gen
    input_batch = ctx.input_batch
    mask = ctx.mask
    model_input = ctx.model_input
    noisy_images = ctx.noisy_images
    target_batch = ctx.target_batch
    timesteps = ctx.timesteps
    # Sample or load timesteps
    if batch_data and "timestep" in batch_data:
        timesteps = batch_data["timestep"]
        if isinstance(timesteps, torch.Tensor):
            timesteps = timesteps.to(target_batch.device)
        elif isinstance(timesteps, list | tuple):
            timesteps = torch.tensor(timesteps, device=target_batch.device, dtype=torch.long)
    else:
        timesteps = self.sample_timesteps(batch_size, iteration=current_step).to(
            target_batch.device
        )

    # Prepare forward process based on diffusion type
    is_cold_diffusion = self._is_cold_diffusion()
    is_latent_diffusion = self._is_latent_diffusion()

    # Initialize noise to None — only set for Gaussian / LDM paths
    # (cold diffusion uses deterministic degradation, no additive noise)
    noise: torch.Tensor | None = None

    if is_latent_diffusion:
        # [DATA LEAKAGE FIX] Encode target to latent space and add noise.
        # Previously, model_input was set to raw target_batch (clean GT pixels)
        # without encoding or noise injection — the denoise_net received the
        # clean target and could learn the identity function (zero loss trivially).
        # Correct LDM procedure (Rombach et al. CVPR 2022):
        #   1. Encode GT image → latent z_0 via frozen autoencoder
        #   2. Add Gaussian noise: z_t = q_sample(z_0, t, ε)
        #   3. Denoise_net predicts ε from z_t
        gen = (
            self.generator_model.module
            if hasattr(self.generator_model, "module")
            else self.generator_model
        )
        if hasattr(gen, "encode_to_latent"):
            latent_z0 = gen.encode_to_latent(target_batch)
        else:
            # CLAUDE.md pitfall #9 — no silent fallback. A latent
            # diffusion strategy on a generator without
            # ``encode_to_latent`` is a configuration bug: the
            # pixel-space fallback produces a different training
            # objective and quietly corrupts results. Fail loud so
            # the smoke wrapper catches it.
            raise TypeError(
                f"[Latent Diffusion] Generator {type(gen).__name__} does not "
                "implement encode_to_latent(); cannot run latent-diffusion "
                "training. Either (a) switch to a pixel-space diffusion "
                "strategy via training.training_mode='diffusion' / set "
                "training.diffusion.latent=false, or (b) wrap the generator "
                "in a VAE that exposes encode_to_latent(target_batch) -> "
                "latent tensor."
            )

        noise = torch.randn_like(latent_z0)
        noisy_images = self.q_sample(latent_z0, timesteps, noise)
        model_input = noisy_images
    elif is_cold_diffusion:
        # Which tensor the forward process degrades (issue #536). VALIDATION
        # always degrades ``input_batch`` — re-masking the fully-sampled target
        # at validation leaks ground truth — so degrading ``target_batch`` here
        # trained the model on a distribution it is never evaluated on: with
        # ``target_mode: phase_aligned_mean`` the target's observed lines are
        # sqrt(N)-averaged and noise-free while the measurement's are
        # single-rep. From this arm's step-1 snapshot, std(rep0)=0.0950 vs
        # std(NEX mean)=0.0756, a per-component residual std of 0.0575 —
        # comparable to the signal in this log-scaled k-space.
        diffusion_target = (
            input_batch if self._cold_degradation_source() == "input" else target_batch
        )

        # [SSOT] Check if generator has a kspace_process (unified physics)
        gen = (
            self.generator_model.module
            if hasattr(self.generator_model, "module")
            else self.generator_model
        )
        if hasattr(gen, "kspace_process") and gen.kspace_process is not None:
            # Declared acquired-line counts against the first batch (#2160).
            self._check_acquired_lines(diffusion_target, batch_data, "train")
            self._acquired_plane = self._acquired_plane_of(diffusion_target)
            # Use unified physics process for consistent masks
            noisy_images, mask = gen.kspace_process.q_sample(
                diffusion_target, timesteps, step=resolve_loop_iteration(self)
            )
        else:
            # Legacy path
            mask = self.generate_and_process_mask(
                batch_size=batch_size,
                timesteps=timesteps,
                target_shape=diffusion_target.shape,
                current_step=current_step,
                batch_data=batch_data,
            )
            noisy_images = self.q_sample(diffusion_target, timesteps, mask)

        model_input = noisy_images
    else:
        # A cold process with its own degradation trains on what its reverse loop re-applies.
        gen = (
            self.generator_model.module
            if hasattr(self.generator_model, "module")
            else self.generator_model
        )
        from spectramr.models.diffusion.cold_diffusion import ColdDiffusion
        from spectramr.models.generators.image_cold_diffusion_generator import (
            ImageColdDiffusionGenerator,
        )

        owns_degradation = isinstance(gen, (ColdDiffusion, ImageColdDiffusionGenerator))
        if owns_degradation and gen.degradation_type != "noise":
            noisy_images = gen._degrade(target_batch, timesteps)
            model_input = noisy_images
        else:
            law = forward_noise_law(gen)
            noise = torch.randn_like(target_batch) if law is None else law(target_batch, timesteps)
            noisy_images = self.q_sample(target_batch, timesteps, noise)
            model_input = noisy_images
    ctx.is_cold_diffusion = is_cold_diffusion
    ctx.is_latent_diffusion = is_latent_diffusion
    ctx.mask = mask
    ctx.model_input = model_input
    ctx.noise = noise
    ctx.noisy_images = noisy_images
    ctx.timesteps = timesteps
