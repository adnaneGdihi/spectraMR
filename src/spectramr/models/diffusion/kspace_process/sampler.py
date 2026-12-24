"""The physics-informed cold-diffusion reverse sampler."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from spectramr.infrastructure.physics.data_consistency import (
    DISABLED_DC_METHOD,
    OFF_GRID_DC_METHODS,
    VALID_DC_METHODS,
)
from spectramr.models.diffusion.kspace_process import sampler_sample, sampler_step, sampler_support
from spectramr.models.diffusion.kspace_process.magnitude_ceiling import (
    DEFAULT_CLIP_REFERENCE,
    DEFAULT_REVERSE_CLIP_RATIO,
    VALID_CLIP_REFERENCES,
)
from spectramr.models.diffusion.kspace_process.modes import (
    VALID_REVERSE_MODES,
    resolve_sampling_steps,
    terminal_floor_defect,
    validate_sampler_determinism,
)
from spectramr.models.diffusion.kspace_process.process import KSpaceUndersamplingProcess
from spectramr.models.diffusion.kspace_process.reverse_noise import validate_forward_noise_exclusive
from spectramr.models.diffusion.reverse_freeze import (
    require_reachable_freeze,
    validate_freeze_from_acceleration,
)
from spectramr.models.diffusion.reverse_integrity import validate_integrity_check
from spectramr.models.diffusion.reverse_physics import resolve_reverse_physics
from spectramr.models.diffusion.reverse_refine import validate_refine_alpha

if TYPE_CHECKING:
    from torch import Tensor

    from spectramr.models.diffusion.reverse_step_telemetry import StepRecorder

logger = logging.getLogger(__name__)


class PhysicsInformedColdDiffusion(nn.Module):
    """Cold Diffusion with physics-informed undersampling degradation.

    Combines KSpaceUndersamplingProcess with data consistency enforcement
    for MRI reconstruction.
    """

    #: Lines each sample acquired, set per :meth:`sample` call (#2160).
    measured_lines: Tensor | None = None

    def __init__(
        self,
        model: nn.Module,
        num_timesteps: int,
        max_acceleration: float | None = None,
        center_fraction: float | None = None,
        dc_method: str = "hard",
        dc_weight: float = 1.0,
        sampling_steps: int | None = None,
        reverse_mode: str = "additive",
        reverse_clip_ratio: float = DEFAULT_REVERSE_CLIP_RATIO,
        clip_reference: str = DEFAULT_CLIP_REFERENCE,
        sampler_sigma: float = 0.0,
        sampler_seed: int | None = None,
        selection_rule: str = "fixed",
        refine_alpha: float | None = None,
        *,
        kspace_log_scaled: bool,
        freeze_from_acceleration: float | None = None,
        integrity_check: str = "off",
        decay_envelope: str | None = None,
        projection: str | None = None,
        dc_trust: str | None = None,
        support_radius: int | None = None,
        reverse_dc: str | None = None,
        observed_input: str | None = None,
        noise_order: str | None = None,
        measurement_noise_sigma: Tensor | None = None,
    ) -> None:
        """
        Args:
            kspace_log_scaled: whether the k-space this sampler is handed is
                ``log1p``-compressed (``data.processing.enable_log_scaling``).
                Required and keyword-only ON PURPOSE: ``reverse_clip_ratio`` is
                a PHYSICAL multiplier, so the ceiling must be built with
                :func:`apply_ceiling_ratio`, and a default here would silently
                restore the exponential bound that made a declared 1.3 realise
                29.8x on real M4Raw data (issue #1281). It cannot be inferred
                from the tensor -- compressed and physical k-space are the same
                dtype and shape -- so it is declared, not guessed.
            max_acceleration: the caller's statement of the process's top
                acceleration; checked against ``model.kspace_process``, never built from.
            center_fraction: likewise for the process's centre fraction.
            reverse_mode: reverse-process variant. ``"additive"`` is the legacy
                Bansal-Alg-2 accumulate loop (kept for baselines/repro).
                ``"replace_freeze"`` is the corrected monotone infill: write each
                revealed coefficient once from the (hard-DC'd, magnitude-bounded)
                x0 estimate then freeze it, revealing from the NEXT SCHEDULED
                level (not ``t-1``). Fixes the inference-only magnitude blow-up
                that ``additive`` exhibits under strided schedules with an
                unbounded head (see docs/experiment_11_kspace_cold_diffusion.rst).
            reverse_clip_ratio: in ``replace_freeze``, per-sample ceiling on a
                written coefficient's magnitude = ``ratio × max|observed|``
                (fixed over the trajectory ⇒ provably bounds the output).
            sampler_sigma: C6 reverse-step noise scale. 0.0 (default) keeps the
                sampler fully deterministic, bit-for-bit identical to the
                pre-knob behavior (no generator is even constructed). σ>0 adds
                seeded Gaussian noise to each x0 estimate AFTER data
                consistency, masked off the observed support, BEFORE the
                magnitude clamp — so data consistency and boundedness both
                survive σ>0.
            sampler_seed: seed for the dedicated noise generator. The generator
                is RESEEDED at each ``sample()`` entry, making sampling a
                deterministic function of (measurement, mask, sampler_seed) in either
                module mode, since the reveals read ``cascade_batch_masks`` (#2471):
                same seed ⇒ identical reconstruction, every validation image
                sees the same noise realization (the C7 exchangeability story
                depends on this). ``None`` ⇒ nondeterministic σ>0 draws.
            selection_rule: which lines each reverse step reveals. Only
                ``"fixed"`` (the process' fixed-seed mask cascade) exists;
                validated so a stochastic rule can't slip in unvalidated.
            refine_alpha: weight of each newer estimate of an already-revealed
                coefficient under ``reveal_refine_dc``; required by that mode and
                rejected by every other (``reverse_refine.validate_refine_alpha``).
            freeze_from_acceleration: acceleration at and above which a mode that
                revisits its estimates runs ``replace_freeze_dc`` instead
                (``reverse_freeze``); ``None`` never freezes.
            integrity_check: ``off`` or ``raise``; with ``raise`` every write of
                the reverse loop is checked against ``reverse_integrity``'s
                invariants and the first violation raises.
            decay_envelope, projection, dc_trust, support_radius, reverse_dc: the
                physics options of the reverse loops, validated by
                ``reverse_physics.resolve_reverse_physics``.
        """  # noqa: RUF002
        super().__init__()
        # Fail loud at BUILD, not mid reverse-diffusion. A ``dc_method`` outside
        # the physics SSOT (or one the sampler can neither compute nor delegate)
        # would otherwise only surface on the first validation sample — the
        # 2026-07-05 ``dc_method='adaptive'`` crash (pitfall #9/#15).
        # 'none' is legal only under reverse_dc='unconstrained'; resolve_reverse_physics owns that.
        known = VALID_DC_METHODS | OFF_GRID_DC_METHODS
        if dc_method not in known and dc_method != DISABLED_DC_METHOD:
            raise ValueError(
                f"Unknown dc_method {dc_method!r} for PhysicsInformedColdDiffusion. "
                f"Valid choices: {sorted(known)} or {DISABLED_DC_METHOD!r} "
                "(with reverse_dc='unconstrained')."
            )
        if reverse_mode not in VALID_REVERSE_MODES:
            raise ValueError(
                f"Unknown reverse_mode {reverse_mode!r} for "
                f"PhysicsInformedColdDiffusion. Valid: {sorted(VALID_REVERSE_MODES)}."
            )
        if reverse_mode == "additive":
            # ``additive`` is the DEFAULT here and at two other construction sites,
            # so an arm reaches it by saying nothing -- yet its correctness rests on
            # a precondition nothing checks. ``p_sample``'s update only behaves as a
            # replacement while the cascade is nested; on a leaking family a bin that
            # exits and re-enters is written twice and the contributions sum. It also
            # discards the data-consistency work done on the observed support. It is
            # retained for Bansal Algorithm-2 reproduction, so the honest move is to say
            # so once at construction rather than to change it or leave the default silent.
            logger.warning(
                "reverse_sampling_mode='additive' is the legacy Bansal Alg-2 loop and "
                "is correct ONLY on a nested mask cascade: it double-writes any bin "
                "that leaves and re-enters the support, discards data consistency on "
                "the observed support. Use "
                "'replace_freeze' (or 'replace_freeze_dc') unless you are explicitly "
                "reproducing the Bansal baseline."
            )
        if not (reverse_clip_ratio > 0):
            raise ValueError(f"reverse_clip_ratio must be > 0, got {reverse_clip_ratio!r}.")
        if clip_reference not in VALID_CLIP_REFERENCES:
            raise ValueError(
                f"Unknown clip_reference {clip_reference!r}. Valid: "
                f"{sorted(VALID_CLIP_REFERENCES)}."
            )
        validate_sampler_determinism(sampler_sigma, selection_rule)
        self.refine_alpha = validate_refine_alpha(reverse_mode, refine_alpha)
        self.freeze_from_acceleration = validate_freeze_from_acceleration(
            reverse_mode, freeze_from_acceleration
        )
        self.integrity_check = validate_integrity_check(integrity_check)
        self.physics = resolve_reverse_physics(
            reverse_mode,
            dc_method,
            decay_envelope=decay_envelope,
            projection=projection,
            dc_trust=dc_trust,
            support_radius=support_radius,
            reverse_dc=reverse_dc,
            observed_input=observed_input,
            noise_order=noise_order,
        )
        self.model = model
        self.num_timesteps = num_timesteps
        self.dc_method = dc_method
        self.dc_weight = dc_weight
        self.sampling_steps = resolve_sampling_steps(sampling_steps, num_timesteps)
        self.reverse_mode = reverse_mode
        self.reverse_clip_ratio = float(reverse_clip_ratio)
        self.clip_reference = clip_reference
        self.kspace_log_scaled = bool(kspace_log_scaled)
        # Per-sample noise std for a committed-source Wiener dc_layer; None = its own estimate.
        self._measurement_noise_sigma = measurement_noise_sigma
        self.sampler_sigma = float(sampler_sigma)
        self.sampler_seed = None if sampler_seed is None else int(sampler_seed)
        self.selection_rule = selection_rule
        self._sampler_generator: torch.Generator | None = None
        #: Which member of a multi-sample ensemble the next stream belongs to;
        #: recorded by ``_reseed_sampler_generator`` and added to ``sampler_seed``.
        self._sampler_seed_offset: int = 0

        # The reverse loop degrades with the process the model trained against, built
        # once by ``forward_process_registry.build_forward_process``. A fresh one here
        # would take library defaults (linear schedule, base 1, variable density): the
        # experiment_11 train/sample desync. So a model without one is refused.
        model_process = getattr(model, "kspace_process", None)
        if not isinstance(model_process, KSpaceUndersamplingProcess):
            raise TypeError(
                f"{type(model).__name__} exposes no kspace_process. The reverse sampler "
                "reuses the forward process the model trained against (built by "
                "forward_process_registry.build_forward_process); attach it as "
                "model.kspace_process."
            )
        self.process = model_process
        for name, stated, held in (
            ("max_acceleration", max_acceleration, self.process.max_accel),
            ("center_fraction", center_fraction, self.process.center_fraction),
        ):
            if stated is not None and not math.isclose(float(stated), float(held)):
                raise ValueError(
                    f"{name}={stated!r} disagrees with the model's kspace_process ({held!r}); "
                    "the sampler reads the process, so pass its value or omit the argument."
                )
        require_reachable_freeze(self.freeze_from_acceleration, self.process.max_accel)
        # The forward process owns the training noise level; the reverse denoiser input
        # is re-noised from the same declaration, so one knob drives both sides.
        validate_forward_noise_exclusive(self.process.forward_noise_sigma, sampler_sigma)

        floor_defect = terminal_floor_defect(self.reverse_mode, self.process)
        if floor_defect is not None:
            raise ValueError(floor_defect)

        # What the last reverse call actually ran, declared here so a caller can
        # read the attributes without first having sampled. ``last_terminal_step``
        # is the LOWEST timestep the model was called at, which is not the tail of
        # the schedule: under ``dc_method='hard'`` a step whose reveal is empty is
        # skipped, and on a ladder whose ``mask(0)`` is all-ones that is always the
        # t=0 step, so the terminal rung is scheduled and never evaluated (#2067).
        # Reported rather than inferred -- the previous two were computed and
        # discarded, which is how the skip stayed invisible.
        self.last_effective_steps: int = 0
        self.last_skipped_steps: int = 0
        self.last_terminal_step: int | None = None
        self.last_schedule: list[int] = []
        self.last_frozen: bool = False
        self.last_integrity_steps_verified: int = 0
        self.last_band_divisor_max: Tensor | None = None
        self.last_decay_slope: Tensor | None = None
        self.last_decay_unfitted: Tensor | None = None
        self.last_projection_rejected: Tensor | None = None
        self.last_clip_bind_fraction: Tensor | None = None
        #: ``(bind fraction, mean overshoot)`` of the latest bounded call.
        self.last_call_clip_stats: tuple[Tensor, Tensor] | None = None
        self.step_recorder: StepRecorder | None = None

    reverse_stats = property(sampler_sample.reverse_stats)
    _reseed_sampler_generator = sampler_sample._reseed_sampler_generator
    _active_sampler_generator = sampler_sample._active_sampler_generator
    denoise = sampler_step.denoise
    _renoise_unmeasured = sampler_step._renoise_unmeasured
    _recovered_mask = sampler_step._recovered_mask
    p_sample = sampler_step.p_sample
    sample = sampler_sample.sample
    _observed_support = sampler_support._observed_support
    _magnitude_ceiling = sampler_support._magnitude_ceiling
    _reveal_support = sampler_support._reveal_support
    acquirable_plane = sampler_support.acquirable_plane
    open_plane = sampler_support.open_plane
    _dc_noise_kwargs = sampler_step._dc_noise_kwargs
    _model_dc_layer = sampler_step._model_dc_layer
    _apply_observed_dc = sampler_step._apply_observed_dc
