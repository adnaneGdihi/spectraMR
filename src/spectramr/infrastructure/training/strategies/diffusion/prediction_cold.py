"""Cold-diffusion arm of the validation prediction pass."""

import torch

from spectramr.config.schemas.residual_sampling import residual_calibrating, residual_mode
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    as_validation_prediction,
)
from spectramr.infrastructure.training.strategies.guide_gain_seam import (
    guide_declared,
    placebo_reference,
)
from spectramr.infrastructure.training.strategies.input_noise_gain_seam import (
    gain_declared,
    pre_dc_proposal,
    second_measurement,
)
from spectramr.infrastructure.training.strategies.validation_chunking import forward_in_chunks
from spectramr.models.interfaces.bottleneck import scored_reconstruction


def cold_arm(self, ctx):
    _forward_chunked = ctx._forward_chunked
    _measured = ctx._measured
    _process = ctx._process
    _with_maps = ctx._with_maps
    accel = ctx.accel
    batch_data = ctx.batch_data
    gen_kwargs = ctx.gen_kwargs
    hr_fakes = ctx.hr_fakes
    input_batch = ctx.input_batch
    kwargs = ctx.kwargs
    mask = ctx.mask
    masked_input = ctx.masked_input
    model_input = ctx.model_input
    smaps = ctx.smaps
    start_timestep = ctx.start_timestep
    steps = ctx.steps
    target_batch = ctx.target_batch
    timestep = ctx.timestep
    val_chunk_size = ctx.val_chunk_size
    with_second_repetition = ctx.with_second_repetition
    gen = unwrap_model(self.generator_model)
    # 2026-06-08 OPT-IN true multi-step cold restoration. Default
    # (knob absent/False) keeps the single deterministic forward — a
    # one-shot x0 regressor that posterior-mean-blurs at heavy R. With
    # validation.multistep_cold_sampling ON, run the registered
    # cold_mri reverse loop (PhysicsInformedColdDiffusion.sample):
    # x_T=measurement -> ... -> x_0, enforcing data consistency
    # against the MEASURED k-space every step. Use `masked_input` (the
    # PRE-smap-concat undersampled measurement) and `mask`: sample()
    # does its own physics, so it must NOT get the smap-concatenated
    # model_input. sample() returns K-SPACE (matching forward()), so
    # the downstream cold-branch IFFT in _compute_validation_metrics
    # stays correct — calling generate() (image output) would
    # re-create the DC blob. NOTE (pitfall #18): this makes the val
    # metric measure the ITERATIVE recon, a DIFFERENT quantity than
    # the single-step training loss — re-baseline selection thresholds.
    _multistep = (
        self.config.validation.sampling.enable_multistep_cold
        if self.config.validation is not None
        else False
    )
    if _multistep and not hasattr(gen, "sample"):
        # Non-negotiable 3. The arm DECLARED the multi-step cold
        # reverse loop; silently running the single-step forward
        # instead measures a different quantity and is
        # indistinguishable in the logs from the declared path
        # working. Census (2026-09-01): all 55 arms setting this
        # flag resolve to KSpaceColdDiffusionGenerator, which
        # defines sample() — so this raises on none of them.
        raise AttributeError(
            "validation.sampling.enable_multistep_cold=true, but the "
            f"resolved generator {type(gen).__name__} exposes no "
            "sample(); the multi-step cold reverse loop cannot run. "
            "Set enable_multistep_cold=false to validate with the "
            "single-step forward, or use a generator implementing "
            "sample()."
        )
    if _multistep:
        steps = self._resolve_validation_sampling_steps()
        n_members = self._resolve_validation_ensemble(gen)
        # Chunk the reverse-sampling forward by val_chunk_size to cap
        # peak GPU memory — the single-step path already does this via
        # _forward_chunked; this multi-step path used to bypass it and
        # OOM'd every validation on experiment_11 (see
        # _sample_multistep_chunked).
        # Pass the S-maps SEPARATELY (never folded into
        # ``measurement``): ``sample()`` runs its own physics and
        # must receive pure measured k-space, while the generator
        # re-derives the k-space-domain map stack per reverse step
        # against the current state. Omitting them is what made
        # this path reconstruct through an untrained ChannelAdapter.
        residual = n_members > 1 and residual_mode(self.config.validation.sampling) != "none"
        calibrating = residual_calibrating(self.config.validation.sampling)
        if n_members > 1 and not residual:
            # N stochastic members of the SAME input, one per C6
            # seed offset. The k-space mean goes on as the
            # prediction -- by linearity of the IFFT it is the
            # pixelwise mean of the complex images (on a log-scaled
            # arm that mean is taken in compressed units, like every
            # other k-space average on this path). The members are
            # stashed for the spread, which only means something in
            # the metric domain, so ``_compute_validation_metrics``
            # takes it there.
            with scored_reconstruction(accel, self._rung_mask):
                members = self._sample_ensemble_chunked(
                    gen,
                    masked_input,
                    mask,
                    steps,
                    n_members,
                    smaps=smaps,
                    start_timestep=start_timestep,
                    contrast_idx=gen_kwargs.get("contrast_idx"),
                    reference=gen_kwargs.get("reference"),
                    measured_lines=_measured,
                    measurement_noise_sigma=gen_kwargs.get("measurement_noise_sigma"),
                )
            self._ensemble_members = members
            hr_fakes = members.mean(dim=0)
        else:
            # The one sampler call; under a residual it is the mean mu, unchanged.
            with scored_reconstruction(accel, self._rung_mask):
                hr_fakes = self._sample_multistep_chunked(
                    gen,
                    masked_input,
                    mask,
                    steps,
                    smaps=smaps,
                    start_timestep=start_timestep,
                    contrast_idx=gen_kwargs.get("contrast_idx"),
                    reference=gen_kwargs.get("reference"),
                    measured_lines=_measured,
                    measurement_noise_sigma=gen_kwargs.get("measurement_noise_sigma"),
                )
            # A caller without a rung (the hallucination diagnostic) reads mu only.
            if residual and accel is not None:
                hr_fakes = as_validation_prediction(hr_fakes, target_batch)
                self._residual_rung = self._draw_residual_members(
                    gen,
                    hr_fakes,
                    measurement=masked_input,
                    mask=mask,
                    input_batch=input_batch,
                    gen_kwargs=gen_kwargs,
                    batch_data=batch_data,
                    accel=accel,
                    n_members=n_members,
                    batch_index=kwargs.get("batch_idx"),
                )
            elif calibrating and accel is not None:
                hr_fakes = as_validation_prediction(hr_fakes, target_batch)
                self._calibration_rung = self._calibration_support(
                    gen,
                    hr_fakes,
                    measurement=masked_input,
                    mask=mask,
                    input_batch=input_batch,
                    gen_kwargs=gen_kwargs,
                    batch_data=batch_data,
                    accel=accel,
                )
    else:
        with scored_reconstruction(accel, self._rung_mask):
            hr_fakes = _forward_chunked(
                model_input, timestep, self._is_latent_diffusion(), gen_kwargs
            )

    def _proposal(model_in: torch.Tensor, kwargs_in: dict) -> torch.Tensor:
        out = forward_in_chunks(
            lambda x, t, kw: pre_dc_proposal(
                self._forward_through_model(
                    x,
                    timesteps=t,
                    is_latent_diffusion=False,
                    gen_kwargs={**kw, "return_pre_dc": True},
                )
            ),
            model_in,
            timestep,
            kwargs_in,
            val_chunk_size,
        )
        return as_validation_prediction(out, target_batch)

    wants_gain = with_second_repetition and gain_declared(self.validation_metrics_computer)
    wants_guide = with_second_repetition and guide_declared(self.validation_metrics_computer)
    first = _proposal(model_input, gen_kwargs) if wants_gain or wants_guide else None
    if wants_gain:
        # The network's pre-DC proposal at this rung on both repetitions, with the
        # same mask, maps and conditioning; the scored forward above is untouched.
        second = second_measurement(batch_data, input_batch, mask, _process)
        second_in = second if smaps is None else _with_maps(second)
        self._rung_gain_proposals = (
            first,
            _proposal(second_in, {**gen_kwargs, "kspace_measured": second}),
        )
    if wants_guide:
        # The same input under the guide and under another slice's guide.
        placebo = placebo_reference(gen_kwargs.get("reference"))
        self._rung_guide_proposals = (
            first,
            torch.full_like(first, torch.nan)
            if placebo is None
            else _proposal(model_input, {**gen_kwargs, "reference": placebo}),
        )
    ctx.gen = gen
    ctx.hr_fakes = hr_fakes
    ctx.steps = steps
