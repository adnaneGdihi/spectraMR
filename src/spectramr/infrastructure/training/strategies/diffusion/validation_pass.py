"""DiffusionValidationStep: the validation step of DiffusionTrainingStrategy."""

from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.cascading_validation import resolve_cascade_levels, training_band
from spectramr.infrastructure.training.kspace_line_saliency_recorder import attached_recorder
from spectramr.infrastructure.training.strategies.diffusion.stage_skip import SKIP
from spectramr.infrastructure.training.strategies.diffusion.validation_epilogue import epilogue
from spectramr.infrastructure.training.strategies.diffusion.validation_rung import rung_score
from spectramr.infrastructure.training.strategies.diffusion.validation_rung_timestep import (
    rung_timestep,
)
from spectramr.infrastructure.training.strategies.diffusion.validation_setup import (
    cascade_setup,
    flatten_5d,
)
from spectramr.infrastructure.training.strategies.mixins.validation_targets import (
    score_validation_targets,
)
from spectramr.infrastructure.training.strategies.score_sde_engine import ScoreSDEEngine


@dataclass(slots=True)
class ValidationContext:
    _CASCADING_LEVELS: Any = None
    _curriculum_cap: Any = None
    _is_heldout: Any = None
    _l4_decompress: Any = None
    _l4_enabled: Any = None
    _l4_needs_ifft: Any = None
    _levels_beyond_cap: Any = None
    _levels_evaluated: Any = None
    _levels_skipped: Any = None
    _severity_points: Any = None
    accel: Any = None
    acceleration_realized: Any = None
    all_metrics: Any = None
    batch_data: Any = None
    batch_idx: Any = None
    batch_size: Any = None
    cascade_predictions: Any = None
    cascade_rows: Any = None
    hr_fakes: Any = None
    input_batch: Any = None
    kwargs: Any = None
    max_t: Any = None
    min_t: Any = None
    num_timesteps: Any = None
    scale_factor: Any = None
    sched_accelerator: Any = None
    t_used: Any = None
    target_batch: Any = None
    timestep: Any = None
    timestep_int: Any = None


class DiffusionValidationStep:
    def __init__(self, host) -> None:
        self.host = host

    def run(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        return _run(self.host, input_batch, target_batch, batch_data, **kwargs)


def _run(
    self,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    batch_data: Any = None,
    **kwargs: Any,
) -> dict[str, float]:
    if isinstance(self._score_sde, ScoreSDEEngine) and self._score_sde.owns_validation:
        return self._score_sde.run_validation_step(
            self, input_batch, target_batch, batch_data, kwargs
        )
    batch = (input_batch, target_batch)
    batch_idx = kwargs.get("batch_idx", 0)  # Extract batch_idx for logging control

    # NOTE: there used to be a shim here that tried to reconstruct batch_data
    # from `batch` when it arrived None. It could never fire: `batch` is the
    # tuple assigned on the line above, so `isinstance(batch, dict)` and
    # `hasattr(batch, "mask"/"metadata")` were all False by construction. It
    # read as a safety net while guaranteeing batch_data stayed None for the
    # entire validation path. `batch_data` is now a declared parameter, which
    # is what actually makes the seam live -- do not reintroduce a guard on
    # `batch` here (pitfall #16).

    # Handle potential None return from _prepare_validation_data (legacy support)
    prep_result = self._prepare_validation_data(batch, input_batch, target_batch, batch_data)
    if prep_result is None:
        # Fallback if _prepare_validation_data returns None (legacy/mock path)
        scale_factor = 1.0
    else:
        input_batch, target_batch, scale_factor = prep_result

    # Ensure model is in eval mode for validation
    self.generator_model.eval()

    ctx = ValidationContext()
    ctx.input_batch = input_batch
    ctx.scale_factor = scale_factor
    ctx.target_batch = target_batch
    flatten_5d(self, ctx)
    input_batch = ctx.input_batch
    scale_factor = ctx.scale_factor
    target_batch = ctx.target_batch

    # Cascading acceleration levels: progressively increasing undersampling.
    # Use 3 representative acceleration levels to reduce GPU memory pressure.
    # Full 6-level cascade ([2,4,8,12,16,32]) requires 6 sequential forward passes;
    # 3 levels cover low/mid/high undersampling regimes with 50% less memory overhead.
    #
    # Schedule-aware inversion (2026-05-28, experiment_11 mosaic triage):
    # The previous hard-coded linear inverse ``t = T*(R-base)/(max-base)``
    # only matched the forward schedule when ``acceleration.schedule_type``
    # was ``linear``. For ``schedule_type: step`` with a non-uniform
    # ``acceleration_range`` it picked timesteps that the step schedule
    # then decoded as a DIFFERENT acceleration (R=8 → t=200 → step decodes
    # back to R=4), so the ``val_*_<R>x`` metric columns silently
    # mis-labeled the acceleration. The cascade now routes through
    # ``KSpaceAccelerator.timestep_for_acceleration`` (the SSOT inverse)
    # via the strategy's mask generator.
    #
    # #697: the list was declared here AND in `pipelines/training_loop.py`,
    # agreeing only by coincidence. One SSOT now; a divergence would have
    # mislabelled every column, and a mislabelled number still reads as a
    # number. `self._last_cascade_rows` carries the same sweep in tall form
    # (level and timestep as DATA) for the CSV -- see the module docstring
    # of `core/cascading_validation.py` for why that shape, given the
    # schedule-inversion bug described just above.
    # #1394: the ladder is now DECLARED. It was a module constant, so an
    # arm could widen `undersampling.acceleration_range` for TRAINING while
    # validation stayed pinned at 2/8/32 with no spelling to say otherwise
    # -- the two halves of the loop disagreed by construction.
    # `resolve_cascade_levels` is the sole reader of `CASCADING_LEVELS`
    # (non-negotiable 17); an arm that declares nothing still gets exactly
    # (2, 8, 32), so the default path is unchanged.
    _CASCADING_LEVELS: list[int | float] = list(resolve_cascade_levels(self.config.validation))  # noqa: N806
    # Stamp the RESOLVED ladder, not the declared one. A run that skips a
    # rung (step schedule, off-grid level) is diagnosable from the log
    # alone only if the log says what was asked for in the first place.
    self.logging_service.log_info(
        f"[Cascade] validation ladder = {_CASCADING_LEVELS} "
        f"({'declared via validation.cascade.levels' if self._cascade_levels_declared() else 'framework default'})"
    )
    cascade_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        batch_size = input_batch.size(0)
        # ✅ SSOT: Direct access to model.in_channels
        in_channels = self.config.model.in_channels  # noqa: F841

        num_timesteps = self.num_timesteps
        # Only the fallback inverse and the accel-agnostic pass below use
        # this band now; the schedule-aware answer is no longer clamped
        # into it (#1295). See `core.cascading_validation.training_band`.
        min_t, max_t = training_band(num_timesteps)

        all_metrics: dict[str, float] = {}

        # ── Image / latent-translation arms (no k-space acceleration) ──
        # The cascade below evaluates k-space undersampling robustness
        # (R=2/8/32x) and dereferences ``self.config.acceleration``. An
        # image-domain translator (e.g. the ULF→HF latent-diffusion arm) has
        # no ``acceleration`` block, so the cascade both crashes
        # (AttributeError on ``base_acceleration``, diffusion.py:2746) and,
        # even if guarded, would only ever emit ``val_*_{R}x`` columns —
        # never the plain ``val_psnr`` the arm's ``early_stopping.metric``
        # selects on (pitfall #18). Run one accel-agnostic pass that emits
        # unsuffixed metrics instead. The timestep is inert for the latent
        # sampler (``gen.sample`` runs the full reverse loop; see
        # ``_generate_validation_prediction``), so any value is fine.
        if self.config.undersampling is None:
            timestep = torch.full(
                (batch_size,),
                max_t,
                dtype=torch.long,
                device=input_batch.device,
            )
            timestep_int = max_t  # noqa: F841
            hr_fakes = self._generate_validation_prediction(
                input_batch,
                target_batch,
                timestep,
                batch_data,
                kwargs,
                with_second_repetition=True,
            )
            if hr_fakes is None:
                # The failure sentinel here read as a finite metric and let a
                # run with no prediction report success (#181).
                raise RuntimeError(
                    "Validation produced no prediction: the generator returned "
                    "None without raising, so there is nothing to score."
                )
            single_metrics = score_validation_targets(
                self,
                self._compute_validation_metrics,
                hr_fakes,
                target_batch,
                batch_data,
                input_batch=input_batch,
                timestep=timestep,
                scale_factor=scale_factor,
                batch_idx=batch_idx,
            )
            # The probe runs on BOTH return paths. Emitting it only from
            # the cascade branch would make the key set depend on
            # `config.undersampling`, which is a per-arm config value and so
            # still rank-invariant -- but it would silently drop the
            # terminal-rung readout for every arm that takes this branch,
            # which is the blind spot this whole change exists to close.
            single_metrics.update(
                self._t0_pre_dc_probe_metrics(
                    target_batch, input_batch, batch_data, scale_factor, batch_idx
                )
            )
            return single_metrics

        ctx._CASCADING_LEVELS = _CASCADING_LEVELS
        ctx.target_batch = target_batch
        cascade_setup(self, ctx)
        _severity_points = ctx._severity_points
        for accel, _is_heldout in _severity_points:
            # Free memory between cascading levels to avoid OOM on large models.
            # Kept on purpose (documented OOM history), pinned by
            # test_diffusion_chunked_sampling_no_empty_cache_2026_08.py.
            ctx._is_heldout = _is_heldout
            ctx.accel = accel
            ctx.batch_size = batch_size
            ctx.input_batch = input_batch
            ctx.max_t = max_t
            ctx.min_t = min_t
            ctx.num_timesteps = num_timesteps
            if rung_timestep(self, ctx) is SKIP:
                continue

            ctx._is_heldout = _is_heldout
            ctx.accel = accel
            ctx.all_metrics = all_metrics
            ctx.batch_data = batch_data
            ctx.batch_idx = batch_idx
            ctx.cascade_rows = cascade_rows
            ctx.input_batch = input_batch
            ctx.kwargs = kwargs
            ctx.scale_factor = scale_factor
            ctx.target_batch = target_batch
            if rung_score(self, ctx) is SKIP:
                continue

        # Published for the pipeline to persist. The strategy computes and
        # the pipeline writes: `IMetricsService` declares no CSV surface, so
        # reaching through it from here would bypass its own contract.
        #
        # EXTEND, not assign: `_run_validation` calls this method once per
        # val batch and the cascade is not gated on `batch_idx`, so assigning
        # would publish the LAST batch while the suffixed columns beside it
        # hold a mean over every batch. The pipeline's drain aggregates and
        # then clears, which is what bounds this list to one validation.
        self._last_cascade_rows.extend(cascade_rows)
        # Bound by the held-out test pass only: probes one rung after the scored cascade.
        saliency = attached_recorder(self)
        if saliency is not None and type(self).kspace_line_saliency_forward == "sampler":
            saliency.observe_sampler(self, input_batch, target_batch, batch_data, scale_factor)

        if not all_metrics:
            return {"validation_error": 1.0}

        ctx._CASCADING_LEVELS = _CASCADING_LEVELS
        ctx.all_metrics = all_metrics
        ctx.batch_data = batch_data
        ctx.batch_idx = batch_idx
        ctx.input_batch = input_batch
        ctx.kwargs = kwargs
        ctx.scale_factor = scale_factor
        ctx.target_batch = target_batch
        epilogue(self, ctx)

        return all_metrics
