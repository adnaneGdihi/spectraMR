"""DiffusionValidationPredictor: the validation prediction pass of DiffusionTrainingStrategy."""

import contextlib
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    as_validation_prediction,
    describe_nonfinite_prediction,
)
from spectramr.infrastructure.training.strategies.diffusion.prediction_cold import cold_arm
from spectramr.infrastructure.training.strategies.diffusion.prediction_cold_inputs import (
    cold_inputs,
)
from spectramr.infrastructure.training.strategies.diffusion.prediction_latent import (
    generic_arm,
    latent_arm,
    pixel_arm,
)
from spectramr.infrastructure.training.strategies.diffusion.prediction_maps import coil_maps
from spectramr.infrastructure.training.strategies.mixins.reference_batch import (
    reference_from_batch,
    refuse_stacked_cross_contrast,
)
from spectramr.infrastructure.training.strategies.score_sde_engine import ScoreSDEEngine
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws


@dataclass(slots=True)
class PredictionContext:
    _forward_chunked: Any = None
    _gen: Any = None
    _measured: Any = None
    _process: Any = None
    _with_maps: Any = None
    accel: Any = None
    batch_data: Any = None
    gen: Any = None
    gen_kwargs: Any = None
    hr_fakes: Any = None
    input_batch: Any = None
    is_cold_diffusion: Any = None
    kwargs: Any = None
    mask: Any = None
    masked_input: Any = None
    model_input: Any = None
    noisy_input: Any = None
    smaps: Any = None
    start_timestep: Any = None
    steps: Any = None
    target_batch: Any = None
    timestep: Any = None
    val_chunk_size: Any = None
    with_second_repetition: Any = None


class DiffusionValidationPredictor:
    def __init__(self, host) -> None:
        self.host = host

    def run(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        timestep: torch.Tensor,
        batch_data: Any,
        kwargs: dict,
        *,
        start_timestep: int | None = None,
        with_second_repetition: bool = False,
        accel: float | None = None,
    ) -> torch.Tensor | None:
        return _run(
            self.host,
            input_batch,
            target_batch,
            timestep,
            batch_data,
            kwargs,
            start_timestep=start_timestep,
            with_second_repetition=with_second_repetition,
            accel=accel,
        )


def _run(
    self,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    timestep: torch.Tensor,
    batch_data: Any,
    kwargs: dict,
    *,
    start_timestep: int | None = None,
    with_second_repetition: bool = False,
    accel: float | None = None,
) -> torch.Tensor | None:
    is_cold_diffusion = self._is_cold_diffusion()

    # The zero-filled baseline (#1684 follow-up) is measured from the
    # k-space the model ACTUALLY received, which only exists inside this
    # method: the cold branch below builds its own mask from
    # ``generate_and_process_mask`` (seeded, timestep-dependent), so
    # ``_compute_validation_metrics`` -- which is handed the UNMASKED
    # ``input_batch`` -- cannot reconstruct it without becoming a second,
    # silently-diverging owner of the mask.
    #
    # Cleared UNCONDITIONALLY here and popped (read-and-clear) by the
    # consumer, so the failure mode is a MISSING baseline, never rung N-1's
    # measurement reported under rung N's acceleration. The non-cold branch
    # never sets it, so a non-cold arm emits no ``val_zf_*`` keys at all --
    # on every batch and every rank, which is what the DDP all-reduce's
    # sorted-key packing requires (#1690).
    self._zf_measurement = None
    self._rung_mask = None
    self._rung_measured_maps = None
    self._rung_gain_proposals = None
    self._rung_input_fingerprint = None
    # Same discipline for the ensemble stack (see the class attribute).
    self._ensemble_members = None
    self._residual_rung = None
    self._calibration_rung = None
    if isinstance(self._score_sde, ScoreSDEEngine) and self._score_sde.owns_validation:
        return self._score_sde.predict(self, input_batch)

    # The non-cold samplers draw their noise from the global RNG; it is pinned per
    # batch so repeated passes agree. The cold loops carry their own seeds.
    draws = contextlib.ExitStack()
    if not is_cold_diffusion:
        draws.enter_context(fixed_validation_draws(input_batch.device, kwargs.get("batch_idx")))
    try:
        gen_kwargs = {}

        # Contrast conditioning: pass contrast_idx to the generator during
        # validation too. Extraction goes through the ONE owner,
        # ``_contrast_idx_from_batch`` (non-negotiable 17) -- this site used
        # to re-derive it behind ``isinstance(batch_data, dict)``, the second
        # resolver, with the same tensor/list ladder written out again.
        #
        # That guard could never match. ``select_validation_extra_fields``
        # (pipelines/train.py) forwards ``val_batch`` as ``batch_data``, and
        # ``val_batch`` is a :class:`~spectramr.data.batch_types.TrainingBatch`
        # -- a dataclass, not a mapping, whose non-core fields live in
        # ``.metadata`` and are reachable only through the mapping protocol.
        # So a multi-contrast arm trained CONDITIONED (the train path was
        # fixed in #1931 half 1) and validated UNCONDITIONED, with no error
        # and no log line: the train/val mismatch of pitfall #18, scoring
        # every epoch's checkpoint on a model the metrics never conditioned.
        #
        # The 5D alignment is the owner's now, not this site's. It used to be
        # written out here, and the claim above it -- that only validation
        # flattens B*D, so the expansion belonged to this site alone -- was
        # already false when it was written: the training prep expands at its
        # own `[5D->4D RESHAPE]`, and `_build_generator_kwargs` did not expand
        # at all, which is what broke the t=0 probe. Three sites, one rule.
        #
        # It also derived the record count as `len(batch_data.get("input", ...))`,
        # which answers a different question than "how many ids am I expanding
        # FROM" and reads as equal-to-b_flat whenever the batch's `input` is
        # already flattened -- silently skipping the expansion it exists for.
        c_idx = self._contrast_idx_from_batch(
            batch_data, target_batch.device, flat_batch=int(target_batch.shape[0])
        )
        if c_idx is not None:
            gen_kwargs["contrast_idx"] = c_idx
        refuse_stacked_cross_contrast(batch_data)
        reference = reference_from_batch(
            batch_data, target_batch.device, flat_batch=int(target_batch.shape[0])
        )
        if reference is not None:
            gen_kwargs["reference"] = reference

        # SR3 conditioning at validation (#16): mirror the training path so
        # gen.sample() receives the ULF condition. The sample_kwargs filter
        # below keeps only ("contrast_idx","condition_image"), so without
        # this the conditional LDM would sample UNCONDITIONALLY at eval.
        _gen = (
            self.generator_model.module
            if hasattr(self.generator_model, "module")
            else self.generator_model
        )
        _gen_cfg = getattr(_gen, "config", None)
        if getattr(_gen_cfg, "conditional_translation", False):
            gen_kwargs["condition_image"] = input_batch

        _measured = None
        ctx = PredictionContext()
        ctx._gen = _gen
        ctx._measured = _measured
        ctx.accel = accel
        ctx.batch_data = batch_data
        ctx.gen_kwargs = gen_kwargs
        ctx.input_batch = input_batch
        ctx.is_cold_diffusion = is_cold_diffusion
        ctx.kwargs = kwargs
        ctx.target_batch = target_batch
        ctx.timestep = timestep
        cold_inputs(self, ctx)
        _measured = ctx._measured

        ctx.gen_kwargs = gen_kwargs
        ctx.input_batch = input_batch
        coil_maps(self, ctx)

        if is_cold_diffusion:
            ctx._measured = _measured
            ctx.accel = accel
            ctx.batch_data = batch_data
            ctx.gen_kwargs = gen_kwargs
            ctx.input_batch = input_batch
            ctx.kwargs = kwargs
            ctx.start_timestep = start_timestep
            ctx.target_batch = target_batch
            ctx.timestep = timestep
            ctx.with_second_repetition = with_second_repetition
            cold_arm(self, ctx)
            hr_fakes = ctx.hr_fakes
        elif self._is_latent_diffusion():
            # Latent diffusion: model.forward() returns noise-prediction in
            # latent space, not a decoded image.  Call model.sample() which
            # runs the full reverse diffusion and decodes to image space.
            ctx.gen_kwargs = gen_kwargs
            ctx.target_batch = target_batch
            ctx.timestep = timestep
            latent_arm(self, ctx)
            hr_fakes = ctx.hr_fakes
        elif self._pixel_epsilon is True or getattr(
            unwrap_model(self.generator_model), "generate_is_forward", False
        ):
            # An x0 pixel UNet's generate() is forward(z), with no timestep or condition:
            # validate it through the reverse chain it trained for.
            ctx.gen_kwargs = gen_kwargs
            ctx.target_batch = target_batch
            pixel_arm(self, ctx)
            hr_fakes = ctx.hr_fakes
        else:
            # F13 (2026-05-17 round 5): score-based and consistency
            # generators return *predicted noise* (score-based) or a
            # high-noise-level approximation (consistency) when called
            # via plain forward(). Saving that as "fake_images" produced
            # pure-noise validation PNGs (V2 in the 2026-05-16 smoke
            # mosaic; persisted after the F12 mtime filter).
            #
            # The fix: detect models with a dedicated sampler method
            # (``generate``, ``p_sample_loop``, or
            # ``multistep_inference``) and call it with the clean input
            # so visualization saves the reverse-diffusion output, not
            # an intermediate noised sample. Falls back to the legacy
            # noisy-forward path only when neither method exists.
            ctx.gen_kwargs = gen_kwargs
            ctx.timestep = timestep
            generic_arm(self, ctx)
            hr_fakes = ctx.hr_fakes

        hr_fakes = as_validation_prediction(hr_fakes, target_batch)

        self.logging_service.log_info(
            f"[DIAGNOSTIC] _generate_validation_prediction RETURN: "
            f"hr_fakes={list(hr_fakes.shape)}, target_batch={list(target_batch.shape)}, "
            f"hr_complex={torch.is_complex(hr_fakes)}"
        )

        # WARNING level (not the INFO above) is required for this to be
        # seen at all: ``LoggingService.setup`` clamps every logger to
        # ``logging.sinks.level``, and the cascading-validation arms run at
        # ``warning`` — every INFO diagnostic in this method is discarded
        # before it reaches the log. See ``describe_nonfinite_prediction``.
        nonfinite_report = describe_nonfinite_prediction(hr_fakes)
        if nonfinite_report is not None:
            self.logging_service.log_warning(nonfinite_report)

        return hr_fakes

    except Exception as e:
        # Re-raised, never converted to None: a wiring error here (#1152's
        # TypeError, #181's unknown dc_method) must fail the batch, and
        # `_run_validation` owns per-batch failure accounting and the
        # all-batches-failed verdict.
        e.add_note(
            "Validation generation failed in "
            "DiffusionTrainingStrategy._generate_validation_prediction"
        )
        raise
    finally:
        draws.close()
