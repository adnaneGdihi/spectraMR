"""Loss-term stage of the training loss pass."""

import torch

from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.utils.coil_scoring_basis import batch_unwhitener
from spectramr.models.losses.physics_losses import shared_kspace_images
from spectramr.models.losses.pre_dc_partition import PRE_DC_COLUMNS


def loss_terms(self, ctx):
    acquired_plane = ctx.acquired_plane
    batch_data = ctx.batch_data
    contrast_idx = ctx.contrast_idx
    current_step = ctx.current_step
    diffusion_pair = ctx.diffusion_pair
    epoch = ctx.epoch
    hr_fakes_for_loss = ctx.hr_fakes_for_loss
    is_cold_diffusion = ctx.is_cold_diffusion
    is_latent_diffusion = ctx.is_latent_diffusion
    mask = ctx.mask
    noise = ctx.noise
    noisy_images = ctx.noisy_images
    predicted_output = ctx.predicted_output
    scale = ctx.scale
    target_batch = ctx.target_batch
    target_for_loss = ctx.target_for_loss
    timesteps = ctx.timesteps
    # STEP 7: Compute unified losses
    if (  # noqa: SIM102
        hasattr(self, "context")
        and self.context
        and hasattr(self.context, "loss_fn")
        and (self.env.losses if self.env else None)
    ):
        # Inject configured losses into computer if available
        if "diffusion" in (self.env.losses if self.env else {}):
            self.loss_computer.diffusion_loss_fn = (self.env.losses if self.env else {})[
                "diffusion"
            ]

    # SSOT: Retrieve pre-built losses from environment (bootstrap phase responsibility)
    # Do NOT rebuild losses - use what LossBuilder already created in bootstrap
    losses_dict = {}

    if self.env and hasattr(self.env, "losses") and self.env.losses:
        # Filter to component losses (exclude wrapper losses like generator_loss, discriminator_loss)
        for loss_name, loss_fn in self.env.losses.items():
            if loss_name not in ["generator_loss", "discriminator_loss", "main"]:
                losses_dict[loss_name] = loss_fn

    if losses_dict:
        self.logging_service.log_debug(
            f"Using {len(losses_dict)} pre-built losses from bootstrap: {list(losses_dict.keys())}"
        )

    smaps = getattr(self, "_current_smaps", None)
    # ── DIAGNOSTIC: log what's actually fed to the loss computer ──
    # Triggered by experiment_11_kspace_cold_diffusion CSV showing
    # complex_l1=0.0/log_spectral=0.0 in training. The user asked us to
    # confirm the loss inputs are in the domain we think they are. The
    # output is INFO-level so it appears once per first-iteration; bump
    # to DEBUG once the values are confirmed sensible.
    if not getattr(self, "_loss_input_diag_logged", False):
        try:

            def _stat(t: torch.Tensor) -> str:
                if torch.is_complex(t):
                    mag = t.abs()
                    im_max = t.imag.abs().max().item()
                else:
                    mag = t.abs() if t.dim() > 0 else t
                    im_max = float("nan")
                return (
                    f"shape={tuple(t.shape)} dtype={t.dtype} "
                    f"complex={torch.is_complex(t)} "
                    f"min={float(t.min().item() if not torch.is_complex(t) else mag.min()):.4e} "
                    f"max={float(t.max().item() if not torch.is_complex(t) else mag.max()):.4e} "
                    f"imag_abs_max={im_max:.4e}"
                )

            self.logging_service.log_info(f"[LOSS-INPUT DIAG] pred={_stat(hr_fakes_for_loss)}")
            self.logging_service.log_info(f"[LOSS-INPUT DIAG] target={_stat(target_for_loss)}")
            self.logging_service.log_info(
                f"[LOSS-INPUT DIAG] losses_dict_keys={sorted((losses_dict or {}).keys())}"
            )
        except Exception as _exc:  # never let diag break training
            self.logging_service.log_debug(f"[LOSS-INPUT DIAG] failed: {_exc}")
        self._loss_input_diag_logged = True

    # The pre-DC terms join the computer's one stack, which weighs them off the table.
    pre_dc_terms, pre_dc_inactive = self._pre_dc_fidelity_terms(
        predicted_output, target_for_loss, mask, acquired_plane
    )
    # Terms that bridge the same operand to the image domain share one iFFT.
    with shared_kspace_images():
        loss_output = self.loss_computer.compute(
            pred=hr_fakes_for_loss,
            target=target_for_loss,
            **({"extra_components": pre_dc_terms} if pre_dc_terms else {}),
            **({} if diffusion_pair is None else {"diffusion_pair": diffusion_pair}),
            epoch=epoch,
            iteration=current_step,
            timesteps=timesteps,
            # The G step feeds the critic independently of the D step: the
            # computer calls ``discriminator(pred)`` itself
            # (unified_diffusion_reconstruction.py:511). Wrapping it here routes
            # that call through the SAME converter the D step uses, so the
            # critic cannot see one domain while training and another while
            # scoring the generator (#1920). Built per step, never cached: the
            # wrapper holds no tensors, and a cached one goes stale on any
            # EMA/DDP swap of ``discriminator_model``.
            discriminator=self._critic_for_domain(self.discriminator_model),
            # Condition the G step's critic call exactly as the D step conditions
            # its own (#1931). Built from THIS step's ``timesteps`` and
            # ``contrast_idx`` -- both already in scope here; ``contrast_idx``
            # was simply never passed on. A critic trained with labels but
            # queried without them is a different function, so the generator
            # would be chasing a gradient from a critic it never faces.
            critic_cond=self._critic_conditioning(timesteps, contrast_idx),
            losses_dict=losses_dict if losses_dict else None,
            smaps=smaps,
            mask=mask,
            **({} if acquired_plane is None else {"acquired": acquired_plane}),
            # Non-Cartesian arms measure off-grid samples that ``q_sample``
            # grids away, so the sample-domain fidelity term cannot recover
            # them from ``pred``/``target``. Same out-of-band route ``smaps``
            # takes, and ``None`` on every Cartesian arm.
            sample_measurement=self._sample_measurement_for_loss(),
        )

    total_loss = loss_output.total

    if self._timestep_window is not None:
        # The ε pair when the net predicts noise, else the x0/k-space pair the terms score.
        pair = diffusion_pair or (hr_fakes_for_loss, target_for_loss)
        self._record_timestep_error(pair, timesteps)

    self._loss_dict_reuse.clear()
    self._loss_dict_reuse.update(loss_output.components)
    for name, column in PRE_DC_COLUMNS.items():
        if name in self._loss_dict_reuse:
            self._loss_dict_reuse[column] = self._loss_dict_reuse.pop(name).detach()
    self._loss_dict_reuse.update(pre_dc_inactive)
    self._loss_dict_reuse["g_total_loss"] = total_loss

    # STEP 8: Compute training metrics. Read the LIVE iteration from the
    # loop_state seam — the old ``self.env.step`` was a frozen 0, so the
    # ``current_step % train_metric_interval`` throttle in
    # ``_compute_training_metrics`` fired EVERY step (pitfall #16).
    current_step = resolve_loop_iteration(self)
    self._train_metric_scale = scale if is_cold_diffusion else None
    self._train_metric_unwhitener = (
        batch_unwhitener(batch_data, self.config) if is_cold_diffusion else None
    )
    # A latent arm's loss pair is (eps_hat, eps); its train_* image metrics score
    # the decoded x0 estimate against the image target instead (#186).
    self._train_metric_latent = (
        (noisy_images, timesteps, target_batch)
        if is_latent_diffusion and noise is not None
        else None
    )
    if ctx.train_pair_is_image:
        train_metrics = self._compute_training_metrics(
            pred=hr_fakes_for_loss,
            target=target_for_loss,
            config=self.config,
            current_step=current_step,
        )
        self._loss_dict_reuse.update(train_metrics)
    ctx.current_step = current_step
