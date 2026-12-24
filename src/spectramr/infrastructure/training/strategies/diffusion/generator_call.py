"""Generator-call helpers of DiffusionTrainingStrategy: kwargs, conditioning and the forward."""

from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import align_scale_to_batch, read_batch_field
from spectramr.infrastructure.training.schedulers.pixel_reverse_chain import (
    concat_input_condition,
)
from spectramr.infrastructure.training.strategies.diffusion.config_reads import (
    noise_sigma_source,
    resolved_once,
)
from spectramr.infrastructure.training.strategies.mixins.reference_batch import (
    reference_from_batch,
    refuse_stacked_cross_contrast,
)
from spectramr.infrastructure.training.strategies.mixins.utils import masked_measurement
from spectramr.models.diffusion.reverse_training import training_reads_acquired


def _sample_measurement_for_loss(self) -> Any:
    """The rung measurement a non-Cartesian forward process just published.

    ``None`` on every Cartesian arm: the grid process degrades bins in
    place and has no sample axis, so a sample-domain term correctly finds
    nothing to score and the absence is the answer rather than a failure.
    """
    gen = (
        self.generator_model.module
        if hasattr(self.generator_model, "module")
        else self.generator_model
    )
    return getattr(getattr(gen, "kspace_process", None), "last_sample_measurement", None)


def _measurement_noise_sigma(
    self, batch_data: Any, measurement: torch.Tensor
) -> torch.Tensor | None:
    """Per-sample ``[batch]`` noise std for a sigma-supplying ``noise_sigma_source``, else None.

    The source's raw-unit noise level carried into the loader's normalised units by
    each sample's ``kspace_scale`` (``coil_basis.measurement_noise_sigma``, the one
    owner). Read from the arm's own SSOT block, so training and validation hand the
    DC layer one value.
    """
    from spectramr.infrastructure.physics import coil_basis

    source = resolved_once(self, "noise_sigma_source", noise_sigma_source)
    if not coil_basis.supplies_noise_sigma(source):
        return None
    scale = read_batch_field(batch_data, "kspace_scale")
    if scale is None:
        raise ValueError(
            f"physics.data_consistency.noise_sigma_source is {source!r}, but the batch "
            "carries no kspace_scale to bring the raw-unit noise level to the model's units."
        )
    batch, device = measurement.shape[0], measurement.device
    scale = align_scale_to_batch(scale, batch, field="kspace_scale", device=device)
    coils = coil_basis.declared_coil_count(
        measurement, unwrap_model(self.generator_model).out_channels
    )
    sigma = coil_basis.measurement_noise_sigma(source, scale, coils, self.config.data.dataset_type)
    return sigma.to(device)


def _build_generator_kwargs(
    self,
    is_cold_diffusion: bool,
    is_latent_diffusion: bool,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    batch_data: Any,
    mask: torch.Tensor | None = None,
    acquired: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Build kwargs dictionary for generator forward pass.

    Args:
        is_cold_diffusion: Whether using cold diffusion variant.
        is_latent_diffusion: Whether using latent diffusion variant.
        input_batch: Undersampled/noisy input tensor.
        target_batch: Ground truth tensor.
        batch_data: Batch metadata dictionary.
        mask: K-space mask (for cold diffusion).
        acquired: ``[B, 1, H, W]`` plane of the lines the scanner wrote, for a
            generator whose geometry planes or trained operators read it. The reverse loops pass
            the same plane from ``measured_lines``, so training and sampling
            condition on one definition.

    Returns:
        Dictionary of kwargs for generator forward pass.
    """
    gen_kwargs = {}

    if is_cold_diffusion:
        gen_kwargs["mask"] = mask
        # The MASKED measurement, as validation passes it: the output ceiling is read off this
        # tensor, so the unmasked single repetition would build it from bins inference never sees.
        gen_kwargs["kspace_measured"] = (
            input_batch if mask is None else masked_measurement(input_batch, mask)
        )
        noise_sigma = self._measurement_noise_sigma(batch_data, gen_kwargs["kspace_measured"])
        if noise_sigma is not None:
            gen_kwargs["measurement_noise_sigma"] = noise_sigma
        if acquired is not None and training_reads_acquired(self.generator_model):
            gen_kwargs["acquired"] = acquired

    # Inject smaps into generator kwargs
    if hasattr(self, "_current_smaps") and self._current_smaps is not None:
        gen_kwargs["smaps"] = self._current_smaps

    # Pass accelerator_kwargs from config if available
    if hasattr(self.config, "undersampling") and self.config.undersampling:
        accelerator_kwargs = (
            self.config.undersampling.accelerator_kwargs
            if hasattr(self.config.undersampling, "accelerator_kwargs")
            else None
        )
        if accelerator_kwargs:
            gen_kwargs.update(accelerator_kwargs)

    if hasattr(self, "prior_model") and self.prior_model is not None:
        with torch.no_grad():
            prior = self.prior_model(input_batch)
            gen_kwargs["conditioning"] = prior

            sens = read_batch_field(batch_data, "sensitivity", "sensitivity_maps")
            if sens is not None:
                gen_kwargs["sensitivity_maps"] = sens.to(target_batch.device)

    # Contrast conditioning: pass contrast_idx to generator.
    # ``_forward_through_model`` writes the same key on the train path, from
    # the value ``_prepare_diffusion_inputs`` extracted; sharing one owner
    # for the extraction makes the two writes identical by construction
    # rather than by coincidence. This write is load-bearing on its own for
    # the t=0 pre-DC probe, which builds generator kwargs without going
    # through ``_prepare_diffusion_inputs`` at all.
    # `flat_batch` is the generator's own row count, not the record count:
    # validation hands this method an already-flattened B*D input, and the
    # t=0 pre-DC probe builds its timesteps from exactly this number
    # (`build_t0_timesteps(model_input.shape[0])`), so anchoring on it is
    # what keeps `t_emb` and `contrast_emb` the same length.
    contrast_idx = self._contrast_idx_from_batch(
        batch_data, target_batch.device, flat_batch=int(input_batch.shape[0])
    )
    if contrast_idx is not None:
        gen_kwargs["contrast_idx"] = contrast_idx

    # SR3 conditioning (#16): thread the image-space input (ULF) as the
    # LDM's condition_image ONLY when the generator advertises conditional
    # translation. Without this the latent-diffusion forward runs
    # unconditionally — the ULF input is never seen (the 2026-07 facade).
    refuse_stacked_cross_contrast(batch_data)
    reference = reference_from_batch(
        batch_data, target_batch.device, flat_batch=int(input_batch.shape[0])
    )
    if reference is not None:
        gen_kwargs["reference"] = reference

    if is_latent_diffusion:
        gen = (
            self.generator_model.module
            if hasattr(self.generator_model, "module")
            else self.generator_model
        )
        _gen_cfg = getattr(gen, "config", None)
        if getattr(_gen_cfg, "conditional_translation", False):
            gen_kwargs["condition_image"] = input_batch

    return gen_kwargs


def _forward_through_model(
    self,
    model_input: torch.Tensor,
    timesteps: torch.Tensor,
    is_latent_diffusion: bool,
    gen_kwargs: dict[str, Any],
    contrast_idx: torch.Tensor | None = None,
) -> Any:
    """Forward pass through generator model.

    Args:
        model_input: Processed input tensor for model.
        timesteps: Timestep tensor for diffusion models.
        is_latent_diffusion: Whether using latent diffusion.
        gen_kwargs: Additional kwargs for generator.

    Returns:
        Raw output from generator model.
    """
    if contrast_idx is not None:
        gen_kwargs["contrast_idx"] = contrast_idx

    if is_latent_diffusion:
        # Forward the SR3 condition + contrast context that
        # _build_generator_kwargs assembled. The latent forward signature is
        # forward(x, timesteps, context=None, condition_image=None); a bare
        # call (the old code) dropped BOTH, running unconditionally (#16).
        ctx_idx = gen_kwargs.get("contrast_idx")
        context = {"contrast_idx": ctx_idx} if ctx_idx is not None else None
        return self.generator_model(
            model_input,
            timesteps=timesteps,
            context=context,
            condition_image=gen_kwargs.get("condition_image"),
        )
    else:
        from spectramr.infrastructure.training.strategies.mixins.utils import timestep_kwarg_for

        # For wrapped models (DataParallel, DistributedDataParallel),
        # introspect the underlying module's forward signature.
        gen_forward = self.generator_model.forward
        if hasattr(self.generator_model, "module"):
            underlying = self.generator_model.module
            if hasattr(underlying, "forward"):
                gen_forward = underlying.forward

        # Remove 'timesteps' from gen_kwargs so it is not duplicated when
        # we pass it explicitly below (avoids "multiple values" TypeError).
        gen_kwargs.pop("timesteps", None)

        time_kwarg = timestep_kwarg_for(gen_forward)
        call_kwargs = dict(gen_kwargs)
        if time_kwarg is not None:
            call_kwargs[time_kwarg] = timesteps
        return self.generator_model(model_input, **call_kwargs)


def _conditions_on_input(self) -> bool:
    """Whether ``training.diffusion.condition_on_input`` is on, read once."""
    cached = getattr(self, "_condition_on_input_flag", None)
    if cached is None:
        # ``is True`` (not ``bool(...)``): the schema field is a validated
        # bool, so a real config gives True/False, while a MagicMock config
        # in unit tests gives a truthy mock — which must NOT enable the
        # concat (it would feed a 2-channel input to a 1-channel model).
        cached = self.config.training.diffusion.condition_on_input is True
        self._condition_on_input_flag = cached
    return cached


def _maybe_condition_on_input(
    self,
    model_input: torch.Tensor,
    *,
    input_batch: torch.Tensor,
    noisy_images: torch.Tensor,
    is_cold_diffusion: bool,
    is_latent_diffusion: bool,
) -> torch.Tensor:
    """Concatenate the LR/ULF input onto the noised target (conditional diffusion).

    Gated on ``training.diffusion.condition_on_input`` (default off, so every
    existing arm is byte-identical). No-op for cold/latent diffusion and when
    another conditioning step already extended the channel axis (detected via
    ``model_input is not noisy_images`` — e.g. the smaps concat). The model's
    ``in_channels`` must account for the extra channels (noisy + condition).
    """
    if not self._conditions_on_input() or is_cold_diffusion or is_latent_diffusion:
        return model_input
    if model_input is not noisy_images:
        # smaps / other conditioning already concatenated — don't double up.
        return model_input
    return concat_input_condition(model_input, input_batch)
