"""Critic wiring of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort
from spectramr.models.diffusion.reverse_operators import refuse_inference_only_for_selection


def _adversarial_loss_computer(self):
    """The GAN loss computer used for the DISCRIMINATOR step only.

    ``self.loss_computer`` is the diffusion one and has no
    ``compute_discriminator_loss`` -- correctly, since the generator's
    objective here is a denoising one. But the critic's objective is a GAN
    objective whatever the generator is doing, so the D step needs its own
    computer. Built lazily and cached, so a diffusion arm WITHOUT a
    discriminator never constructs it.

    Reuses ``UnifiedGANLossComputer`` rather than reimplementing the
    real/fake terms, so the R1 schedule, gradient penalty and pre-weighting
    behave identically to a GAN arm (non-negotiable 17: one owner for the
    adversarial objective).
    """
    computer = getattr(self, "_adv_loss_computer", None)
    if computer is None:
        from spectramr.models.losses.computers import UnifiedGANLossComputer

        computer = UnifiedGANLossComputer(self.config, self.device, self.env.losses)
        self._adv_loss_computer = computer
    return computer


def _fake_for_critic(
    self,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    epoch: int,
    iteration: int,
    batch_data: Any = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """The generator sample the discriminator scores, its conditioning, and its real.

    The D step used to call ``self.env.generator(input_batch)`` -- ONE
    positional argument, no timestep, no ``q_sample``. That is not the
    diffusion forward. A denoiser whose ``forward`` requires ``timesteps``
    raises ``TypeError``; one that defaults it runs at an undefined
    timestep. Either way the critic was scoring something the generator
    never produces, while the generator's own loss path went through
    ``_prepare_diffusion_inputs`` -> ``_forward_through_model`` ->
    ``_extract_and_fix_output``. Training a critic on one distribution and
    consulting it about another makes its score meaningless.

    So this runs the SAME sequence, through the SAME helpers (non-negotiable
    17 -- each step keeps its one owner; only the orchestration is repeated,
    because the loss path's copy is fused with LDM target-override logic
    that has no meaning for a critic).

    ``timesteps`` are drawn afresh: the critic must see the generator's
    output distribution across the schedule, not at one fixed t.

    Returns ``(fake, critic_cond, real)``. ``critic_cond`` is the ``t`` and
    ``contrast_idx`` THIS sample was drawn at, which both this method and
    the loss path already computed and this method used to discard (#1931).
    It must be returned rather than recomputed by the caller: ``t`` is
    sampled here, so a caller drawing its own would label the sample with a
    timestep it was not generated at.

    The same payload conditions the REAL side of the D step. That is
    correct for a label-style conditioning -- the critic must separate real
    from fake *within* a condition, and giving the two sides different
    labels would let it win by reading the label instead of the image. Note
    this makes ``t`` a difficulty label on a clean-domain reconstruction,
    NOT a shared corruption level: unlike Diffusion-GAN, the real sample is
    not re-noised to ``t``.

    ``real`` is the third return for the same reason ``critic_cond`` is the
    second: this method PREPARES it and used to throw it away. The
    preparation rebinds ``target_batch`` -- ``apply_kspace_normalization``
    when the batch reaches the step unnormalized, the 5D->4D flatten, and
    ``_extract_and_fix_output``'s complex/real alignment and channel
    truncation. The caller's ``target_batch`` has been through none of
    that, so scoring this ``fake`` against it hands the critic a pair that
    differs by a transform rather than by realism -- silently, since both
    keep the same shape and dtype. One owner for the pair (non-negotiable
    17): whoever builds the fake also names the real it was built against.
    """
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
        input_batch, target_batch, target_batch.size(0), iteration, epoch, batch_data
    )
    model_input = self._maybe_condition_on_input(
        model_input,
        input_batch=input_batch,
        noisy_images=noisy_images,
        is_cold_diffusion=is_cold_diffusion,
        is_latent_diffusion=is_latent_diffusion,
    )
    gen_kwargs = self._build_generator_kwargs(
        is_cold_diffusion=is_cold_diffusion,
        is_latent_diffusion=is_latent_diffusion,
        input_batch=input_batch,
        target_batch=target_batch,
        batch_data=batch_data,
        mask=mask,
        # Read, not consumed: the loss step that follows owns the stash.
        acquired=self._acquired_plane,
    )
    predicted_output = self._forward_through_model(
        model_input=model_input,
        timesteps=timesteps,
        is_latent_diffusion=is_latent_diffusion,
        gen_kwargs=gen_kwargs,
        contrast_idx=contrast_idx,
    )
    _eafo_target = noise if (is_latent_diffusion and noise is not None) else target_batch
    fake, aligned_target = self._extract_and_fix_output(
        predicted_output=predicted_output,
        target_batch=_eafo_target,
        scale=scale,
        input_batch=input_batch,
        is_cold_diffusion=is_cold_diffusion,
        mask=mask,
    )
    # On the LDM path ``_extract_and_fix_output`` was handed ``noise``, so
    # what it returns is an aligned NOISE tensor, not data. The critic's
    # real is never noise -- fall back to the prepared ``target_batch``,
    # which is still the rebound one, just without that method's alignment.
    critic_real = target_batch if (is_latent_diffusion and noise is not None) else aligned_target
    return fake, self._critic_conditioning(timesteps, contrast_idx), critic_real


def _critic_conditioning(
    self,
    timesteps: torch.Tensor | None,
    contrast_idx: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """The conditioning payload for this arm's critic, or ``{}`` (#1931).

    Gated on the REGISTRY, never on the critic object. The decision is
    ``does the configured critic name declare
    supports_contrast_conditioning`` -- read from the model registry by the
    name in ``model.discriminator_component.name``, which is the same fact
    the Tier-1 audit check reads when it decides whether a multi-contrast
    arm may carry this critic. One owner, so audit and runtime cannot
    disagree.

    **Deliberately not ``_callable_accepts_kwarg`` or any other signature
    probe.** Introspection-guarded forwarding is precisely the mechanism
    that dropped ``contrast_idx`` at the generator seam and made #1931
    necessary: it turns "this critic cannot take the payload" into silent
    unconditioned training instead of an error. Gating on the declaration
    makes the flag load-bearing at runtime -- a critic that declares it and
    cannot accept the kwargs raises on step 1.

    Returns ``{}`` for every critic that does not declare the flag, which
    reproduces the unconditioned call byte-for-byte. That is the path all
    but one arm in the corpus take.
    """
    config = self.env.config if self.env else self.config
    name = self._critic_component_name(config)
    if name is None:
        return {}
    # ``model_supports`` reads the nested ``ModelCapabilities`` dataclass,
    # the one owner of every capability flag since #1916. This comment
    # said the opposite until that fix -- the flag really did live only at
    # the top level, and the nested reader answered None for all 28
    # critics declaring it -- but that split is deleted, so the two
    # spellings now return the same answer. Still the reader
    # ``_contrast_aware_critics`` uses, so the audit and this gate cannot
    # disagree about one critic.
    from spectramr.models.registry_capability_queries import model_supports

    if not model_supports(name, "supports_contrast_conditioning"):
        return {}
    # A declared-aware critic with nothing to condition ON is a
    # configuration error, not a reason to score unconditioned: the arm
    # asked for a conditioned critic and would otherwise train a whole run
    # without saying the conditioning was missing (non-negotiable 3). Let
    # the critic own the raise so there is exactly one message.
    return {"timesteps": timesteps, "contrast_idx": contrast_idx}


def _wire_critic_smaps(self, discriminator: Any) -> None:
    """Give a bridging critic the coil sensitivities of the current batch.

    A PROVIDER, not a value. ``_current_smaps`` is populated inside
    ``_prepare_diffusion_inputs``, which the D step reaches through
    ``_fake_for_critic`` and the G step reaches inside the base closure --
    i.e. *after* this wiring runs, on both paths. Pushing a tensor here
    would hand the critic the previous step's maps, or none at all on the
    first step; a callable resolved at forward time is correct in both
    closures with one wiring point.

    A critic that does not expose the seam is left alone, so this is a
    no-op for every existing discriminator.
    """
    setter = getattr(discriminator, "set_smaps_provider", None)
    if setter is None:
        return
    setter(
        self._select_batch_compatible_smaps,
        kspace_log_scaled=self._kspace_log_scaled_for_maps(),
    )


def _refuse_untrained_operators(self) -> None:
    """A training run selects on validation output, so a k-space filling cohort arm whose sampler
    applies an operator the training forward never applies refuses (cohort rule)."""
    if not is_kspace_filling_cohort(self.env.config if self.env else self.config):
        return
    gen = getattr(self.generator_model, "module", self.generator_model)
    if hasattr(gen, "inference_only_operators"):
        # The generator already subtracted what its forward trains, so nothing more is.
        refuse_inference_only_for_selection(gen.inference_only_operators(), frozenset())
