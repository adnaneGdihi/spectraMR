"""The reverse loop of ``sample``: sampler resolution, state stash, reverse pass."""

import inspect
import logging

from spectramr.infrastructure.physics.data_consistency import (
    dc_passthrough_center_patch,
)
from spectramr.infrastructure.physics.dc_mask import target_channels
from spectramr.models.generators.bridge_seats import (
    needs_noise_sigma,
)

logger = logging.getLogger(__name__)


def reverse_loop(
    self,
    measurement,
    mask,
    inference_timesteps,
    start_timestep,
    seed_offset,
    _contrast_arg,
    _measured_lines,
    _noise_sigma,
    _reference_arg,
    _smaps_arg,
):
    # Route through the SamplerRegistry so YAML's `training.diffusion.sampler`
    # choice (cold_mri / cold_mri+guidance / dps_posterior / pi_gdm / dds /
    # red / pnp_admm) is honoured rather than silently bypassed.
    # Audit finding B3: previously this method directly constructed
    # PhysicsInformedColdDiffusion, ignoring guidance_scale/cond_drop_prob.
    from spectramr.models.diffusion.samplers import get_sampler

    if mask is None:
        # Never guessed from the non-zeros: structurally zero lines would read as
        # unsampled and a fully sampled input as all ones (#2555).
        from spectramr.models.diffusion.cold_rung import process_rung_mask

        mask = process_rung_mask(
            getattr(self, "kspace_process", None),
            measurement,
            start_timestep,
            _measured_lines,
        )

    # Use configured steps or passed steps
    steps = self._sampling_steps if inference_timesteps is None else inference_timesteps

    sampler_name = getattr(self, "_sampler_name", "cold_mri")
    if self._forward_noise_sigma > 0 and sampler_name != "cold_mri":
        raise ValueError(
            f"forward_noise_sigma={self._forward_noise_sigma:g} re-noises the reverse "
            f"denoiser input, which only the cold_mri sampler runs; sampler "
            f"{sampler_name!r} would ignore it. Use cold_mri or set forward_noise_sigma: 0."
        )
    if self._noise_order_declared and sampler_name != "cold_mri":
        raise ValueError(
            "reverse_noise_order orders the reverse-step noise of the cold_mri sampler; "
            f"sampler {sampler_name!r} would ignore it. Use cold_mri or remove the key."
        )
    sampler = get_sampler(
        sampler_name,
        **self._sampler_kwargs(sampler_name, steps, _noise_sigma, measurement.shape[0]),
    )

    # Iterative Restoration x_T -> x_0.
    #
    # The sampler re-enters ``self.forward(x_t, t)`` with the bare
    # k-space state and no kwargs, so the S-maps have to reach it out
    # of band. Stash them for the loop and RESTORE the previous value
    # afterwards: validation runs between training steps, and leaking a
    # validation batch's maps into the next training step is the
    # mirror-image hazard of the one this fixes.
    # Forward the trajectory head only where the resolved sampler
    # understands it. Passing it unconditionally would TypeError on
    # dps_posterior / pi_gdm / dds / red / pnp_admm, which route through
    # this same method; dropping it in silence would make a caller's
    # explicit request vanish, so an unsupported sampler WARNS
    # (pitfall #15: never quietly ignore a knob that was set).
    _sample_kwargs: dict[str, object] = {}
    _sample_params = inspect.signature(sampler.sample).parameters
    if start_timestep is not None:
        if "start_timestep" in _sample_params:
            _sample_kwargs["start_timestep"] = int(start_timestep)
        else:
            logger.warning(
                "sampler %r does not accept 'start_timestep': requested "
                "trajectory head t=%d ignored, sampling starts fully "
                "degraded at t=%d.",
                sampler_name,
                int(start_timestep),
                self.num_timesteps - 1,
            )
    if seed_offset:
        if "seed_offset" in _sample_params:
            _sample_kwargs["seed_offset"] = int(seed_offset)
        else:
            raise ValueError(
                f"sampler {sampler_name!r} does not accept 'seed_offset': ensemble "
                f"member {int(seed_offset)} would replay member 0's noise stream, "
                "and an ensemble of identical samples is a facade. Use the cold_mri "
                "sampler, or set validation.sampling.ensemble_samples to 1."
            )

    # The lines each sample acquired (#2160): the reverse rungs must count R
    # over them exactly as the forward process that built the measurement did.
    if _measured_lines is not None:
        if "measured_lines" not in _sample_params:
            raise ValueError(
                f"sampler {sampler_name!r} does not accept 'measured_lines': its "
                "reverse rungs would count R over never-acquired lines while the "
                "measurement was built over acquired ones."
            )
        _sample_kwargs["measured_lines"] = _measured_lines

    _prev_smaps = getattr(self, "_current_smaps", None)
    _prev_anchor = getattr(self, "_current_anchor", None)
    _prev_contrast = getattr(self, "_current_contrast_idx", None)
    _prev_reference = getattr(self, "_current_reference", None)
    _prev_noise_sigma = getattr(self, "_current_noise_sigma", None)
    _prev_owns_dc = getattr(self, "_sampler_owns_dc", False)
    # A failed call must not leave the previous call's record to be read as its own.
    self._last_reverse_stats = None
    try:
        if self._backbone_reads_measurement:
            self._current_anchor = self._sample_anchor(measurement, mask)
        if needs_noise_sigma(getattr(self, "seat_plan", ())):
            # The sampler calls forward() bare, so the noise-unit seat reads sigma from here.
            self._current_noise_sigma = _noise_sigma
        if _reference_arg is not None:
            self.set_current_reference(_reference_arg)
        if _smaps_arg is not None:
            self.set_current_smaps(_smaps_arg)
        if _contrast_arg is not None:
            self.set_current_contrast_idx(_contrast_arg)
        # cold_mri passes generator_dc=False on each call; the others call the generator bare.
        self._sampler_owns_dc = sampler_name != "cold_mri"
        with self.mask_scope(mask):
            out = sampler.sample(measurement, mask, **_sample_kwargs)
        # The sampler calls forward() bare, so the centre-patch
        # passthrough gated on ``kspace_measured`` never ran on the
        # reverse path (#2162). It runs once here, after the sampler's
        # last DC step, as it runs after the DC layer in training.
        if self._dc_passthrough_size is not None and not isinstance(out, tuple):
            out = dc_passthrough_center_patch(
                out,
                target_channels(measurement, out.shape[1]),
                target_channels(mask, out.shape[1]),
                self._dc_passthrough_size,
            )
        # The sampler is built per call and discarded, so what its
        # reverse loop actually RAN has to be read off before it goes.
        # Samplers other than cold_mri expose no such record; absent is
        # stamped as absent, never inferred (CLAUDE.md #18).
        self._last_reverse_stats = getattr(sampler, "reverse_stats", None)
        return out
    finally:
        self._sampler_owns_dc = _prev_owns_dc
        self.set_current_smaps(_prev_smaps)
        self._current_anchor = _prev_anchor
        self.set_current_contrast_idx(_prev_contrast)
        self.set_current_reference(_prev_reference)
        self._current_noise_sigma = _prev_noise_sigma
