"""Cold-diffusion input assembly of the validation prediction pass."""

from spectramr.core.validation_fingerprint import input_checksum
from spectramr.infrastructure.training.strategies.diffusion.twin import _pin_twin_rung
from spectramr.infrastructure.training.strategies.measured_map_scoring import (
    measured_map_stash,
    measured_maps_declared,
)
from spectramr.infrastructure.training.utils.image_rung_input import (
    realias_from_target,
    rung_measurement_from_target,
    rung_plane_mask,
)
from spectramr.models.diffusion.reverse_training import training_reads_acquired


def cold_inputs(self, ctx):
    _gen = ctx._gen
    _measured = ctx._measured
    _process = ctx._process
    accel = ctx.accel
    batch_data = ctx.batch_data
    gen_kwargs = ctx.gen_kwargs
    input_batch = ctx.input_batch
    is_cold_diffusion = ctx.is_cold_diffusion
    kwargs = ctx.kwargs
    mask = ctx.mask
    masked_input = ctx.masked_input
    model_input = ctx.model_input
    target_batch = ctx.target_batch
    timestep = ctx.timestep
    if is_cold_diffusion:
        # [DATA LEAKAGE FIX] Use input_batch (dataloader-provided undersampled
        # k-space) instead of re-masking target_batch (fully-sampled ground truth).
        # Re-masking target leaked GT info: at low acceleration, 50%+ of k-space
        # is retained → model trivially reconstructs → 70 dB PSNR.
        # Now we generate a mask for the given acceleration level and apply it
        # to input_batch, which is already degraded by the dataloader.
        # The support this batch acquired (#2160): the rung counts R over it,
        # and the reverse loop below must build its rungs from the same set.
        _process = getattr(_gen, "kspace_process", None)
        if hasattr(_process, "acquired_lines") and input_batch.dim() != 4:
            raise ValueError(
                f"cold-diffusion validation counts acquired lines on a [B, C, H, W] "
                f"input; got {tuple(input_batch.shape)}, so the reverse rungs would "
                "count R over never-acquired lines. Flatten the batch to 4-D first."
            )
        _measured = (
            _process.acquired_support(input_batch)
            if hasattr(_process, "acquired_support") and input_batch.dim() == 4
            else None
        )
        masked_input, mask = self._cold_rung_input_and_mask(
            _process,
            timestep,
            input_batch,
            _measured,
            verify=kwargs.get("batch_idx", 0) == 0,
        )
        # The test pass's line saliency swaps in its perturbed rung copies here.
        perturb = vars(self).get("_line_saliency_perturb")
        if perturb is not None:
            masked_input, mask = perturb(masked_input, mask)

        twin = getattr(self, "validation_twin", None)
        if twin is not None and accel is not None and kwargs.get("batch_idx", 0) == 0:
            _pin_twin_rung(self._twin_rung_pins, accel, mask, _measured)
        gen_kwargs["mask"] = mask
        model_input = masked_input
        # [PHYSICS DC] Pass the measured (undersampled) k-space for Data
        # Consistency — mirrors training path (L877).  DC replaces predicted
        # k-space at SAMPLED locations with the actual measurements.  This
        # is standard MRI physics, NOT leakage: it enforces fidelity to
        # acquired data, just like real inference.
        gen_kwargs["kspace_measured"] = masked_input
        noise_sigma = self._measurement_noise_sigma(batch_data, masked_input)
        if noise_sigma is not None:
            gen_kwargs["measurement_noise_sigma"] = noise_sigma

        # Zero-filled baseline source. ``masked_input``, NOT
        # ``target_batch``: validation masks the noisy single
        # repetition the dataloader delivered, so a target-derived ZF
        # would be a noise-free idealisation no reconstructor can
        # reach -- it would read HIGHER than the model on a healthy
        # run and hide exactly the "worse than zero-filled" verdict
        # this baseline exists to surface.
        self._zf_measurement = masked_input
        # The mask that PRODUCED masked_input, so the measurement-aware
        # metrics score against the declared support instead of
        # re-deriving it from the measurement's non-zeros.
        self._rung_mask = mask
        self._rung_input_fingerprint = input_checksum(masked_input, mask)
        self._rung_acquired = self._acquired_plane_of(input_batch)
        if self._rung_acquired is not None and training_reads_acquired(_gen):
            gen_kwargs["acquired"] = self._rung_acquired
        # Measurement-only maps for the ``_measmaps`` scoring family,
        # calibrated from ``masked_input``, the rung's own measurement.
        # Scoring only: the generator below receives the maps training
        # calibrates, from the unmasked ``input_batch``.
        if measured_maps_declared(self.config):
            self._rung_measured_maps = measured_map_stash(
                masked_input,
                config=self.config,
                log_scaled=self._kspace_log_scaled_for_maps(),
            )
    else:
        model_input = input_batch
        und = self.config.undersampling
        rung_r = (
            accel
            if accel is not None
            else (float(und.base_acceleration) if und is not None else None)
        )
        if und is not None and (
            input_batch.is_complex() or str(self.config.model.input_type).lower() == "kspace"
        ):
            # The rung's own mask on the loader's k-space, so val_*_{R}x tracks R and a
            # posterior sampler receives its measurement. The non-cold path has no
            # forward process, so the mask comes from the image-rung owner.
            mask = rung_plane_mask(
                *input_batch.shape[-2:],
                rung_r,
                float(und.center_fraction),
                input_batch.device,
            )
            model_input = input_batch * mask
            gen_kwargs["mask"] = mask.expand(input_batch.shape[0], -1, -1, -1)
            gen_kwargs["kspace_measured"] = model_input
        elif (
            accel is not None
            and self.config.undersampling is not None
            and self.config.data.image_undersampling
        ):
            # The loader aliased the input once, at base R; re-alias from the target per rung.
            model_input = realias_from_target(
                target_batch, accel, float(self.config.undersampling.center_fraction)
            )
            if "condition_image" in gen_kwargs:
                gen_kwargs["condition_image"] = model_input
        if (
            "kspace_measured" not in gen_kwargs
            and und is not None
            and self._posterior_sampler_declared()
            and not target_batch.is_complex()
            and target_batch.dim() == 4
        ):
            # An image-domain arm: the rung's retrospective acquisition of the target,
            # the same simulation the image re-alias above applies to the input.
            gen_kwargs["kspace_measured"], gen_kwargs["mask"] = rung_measurement_from_target(
                target_batch, rung_r, float(und.center_fraction)
            )
    ctx._measured = _measured
    ctx._process = _process
    ctx.mask = mask
    ctx.masked_input = masked_input
    ctx.model_input = model_input
