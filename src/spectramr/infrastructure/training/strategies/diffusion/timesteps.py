"""Curriculum timestep helpers of DiffusionTrainingStrategy."""

import logging

import torch
import torch.nn.functional as F

from spectramr.core.curriculum import (
    SHORT_RUN_BYPASS_ITERATIONS,
    CurriculumState,
    resolve_curriculum_state,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.bounded_cache import BoundedLRUCache
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    _BALANCED_HIGH_T_UNIFORM_FLOOR,
    _VALID_SAMPLING_STRATEGIES,
)


def _resolve_curriculum_once(self) -> CurriculumState:
    """The curriculum state, resolved on first use and cached thereafter.

    Warns -- once -- when a declared curriculum will not run. WARNING and
    not INFO: `LoggingService.setup` clamps every logger and handler to
    `logging.sinks.level`, and the attention_shootout arms -- the ones that
    declare a curriculum -- set `level: warning`, so an INFO line would be
    discarded on exactly the runs that need it. A knob that was set and did
    not take is not narration.

    The startup knob line carries the same fact for every run
    (`provenance.format_runtime_knobs`), which is the disclosure that does
    not depend on reaching a training step; this warning is the second copy
    for a reader watching the log rather than the banner.
    """
    state = self._curriculum_state
    if state is None:
        state = resolve_curriculum_state(self.config)
        self._curriculum_state = state
        ladder = state.ladder_warning()
        if ladder is not None:
            self.logging_service.log_warning(f"[Curriculum] {ladder} (#2066)")
        if state.suppressed_by is not None:
            self.logging_service.log_warning(
                f"[Curriculum] training.curriculum_start_timestep="
                f"{state.start_timestep} / "
                f"curriculum_ramp_rate={state.ramp_rate} "
                f"is declared but will NOT be applied: "
                f"{state.suppressed_by}. Timesteps are sampled from the "
                f"full range for the whole run. This is the documented "
                f"behaviour, not a fault -- it is warned about because "
                f"nothing downstream distinguishes it from a curriculum "
                f"that ran."
            )
    return state


def _curriculum_timestep_cap(self, iteration: int) -> int | None:
    """Exclusive upper bound of the timesteps training draws at ``iteration``.

    ``T_max = min(T, T_start + iteration * rate)``, floored so the range is
    never empty; ``None`` when no curriculum is effective. One owner for the
    training sampler and for validation's beyond-the-cap count.
    """
    state = self._resolve_curriculum_once()
    if not state.effective:
        return None
    capped = min(self.num_timesteps, int(state.start_timestep + iteration * state.ramp_rate))
    return min(self.num_timesteps, max(self._min_meaningful_timestep() + 2, 2, capped))


def _curriculum_r_max(current_iter: int, r_max_val: float, max_iters: int) -> float:
    """The acceleration-curriculum R_max at ``current_iter`` (Phase 4.2).

    R is held at 2x up to ``SHORT_RUN_BYPASS_ITERATIONS``, then linearly
    interpolated to the configured ``r_max_val`` at iteration 50000. Short
    debug runs (``max_iters <= SHORT_RUN_BYPASS_ITERATIONS``) skip the cap
    and use the full ``r_max_val`` so diagnostics are meaningful
    immediately -- the same threshold as the timestep curriculum's bypass,
    which is why it is imported rather than written out again (#1296).

    Pure function of the live iteration (read from ``self.loop_state`` by the
    caller, WS-3 PR-3) so it is unit-testable in isolation. The regression it
    guards: before the loop_state seam, the caller read the frozen
    ``env.step`` (constant 0), so this always collapsed to the 2x branch.
    """
    if max_iters <= SHORT_RUN_BYPASS_ITERATIONS:
        return r_max_val
    if current_iter <= SHORT_RUN_BYPASS_ITERATIONS:
        return 2.0
    if current_iter >= 50000:
        return r_max_val
    return 2.0 + (r_max_val - 2.0) * (
        (current_iter - SHORT_RUN_BYPASS_ITERATIONS) / (50000 - SHORT_RUN_BYPASS_ITERATIONS)
    )


logger = logging.getLogger(__name__)


def sample_timesteps(self, batch_size: int, iteration: int = 0, *, parent) -> torch.Tensor:
    """Sample random timesteps respecting curriculum cap and sampling strategy.

    [STABILIZATION FIX 3.3] Enforces the iteration-based curriculum cap.
    [STABILIZATION FIX 4.0] Supports weighted timestep sampling strategies
    to prevent 2× acceleration regression during multi-scale training.

    Strategies:
        - 'uniform': Equal probability across [1, T_max] (default, backward-compatible).
        - 'importance': Quadratic bias P(t) ∝ (T_max - t)^2 toward smaller timesteps.
          Makes low timesteps ~4× more likely, preserving easy-case performance.
        - 'balanced_high_t': P(t) ∝ (1-eps)·t/Σt + eps/N — tilts toward the HARD
          high-acceleration regime (experiment_11 negative transfer) while a
          uniform floor keeps low t (R2x) from being starved.

    Args:
        batch_size: Number of timesteps to sample.
        iteration: Current training iteration (for curriculum cap).

    Returns:
        Tensor of sampled timesteps, shape (batch_size,).
    """  # noqa: RUF002
    if self.generator_model.training:
        # 1. Retrieve curriculum config (Step 3.3 SSOT).
        #
        # These are DECLARED ``int | None`` / ``float | None`` fields on
        # TrainingStrategyConfigSchema, so the old ``hasattr(...) else 50`` guard was
        # always True and its fallback was dead code: an arm that simply did
        # not opt into the curriculum got ``start_t = None`` and died at the
        # ``start_t + iteration * rate`` below with
        # ``TypeError: unsupported operand type(s) for *: 'int' and 'NoneType'``
        # on the FIRST training step. Both ldm_two_stage_ulf_to_hf stage-2
        # arms declare neither knob and have max_iterations=200000, so they
        # took this path. hasattr on a schema object tests DECLARATION, never
        # population — the guard for an optional field is ``is not None``.
        #
        # The schema documents the None semantics: "When None the strategy
        # defaults to no curriculum" — so None means sample the full range,
        # not some invented start.
        # [SHORT DEBUG RUN BYPASS] When max_iterations <=
        # SHORT_RUN_BYPASS_ITERATIONS, skip the curriculum cap entirely.
        # The curriculum is designed for long training (100k+ iters); in a
        # short smoke test the ramp never reaches meaningful acceleration
        # (R ~ 1.3x), making the model train on near-identity inputs. This
        # mirrors the diagnostic bypass in _run_diffusion_diagnostics.
        #
        # Both conditions are config-only, so they were resolved once in
        # __init__ (#1296) rather than re-derived on every training step,
        # and a curriculum suppressed here was warned about there instead
        # of vanishing silently.
        # 2. Dynamic cap, or the full range when no curriculum is effective.
        _cap = self._curriculum_timestep_cap(iteration)
        high = self.num_timesteps if _cap is None else _cap

        # 3. Timestep floor, derived from the DEGRADATION OPERATOR rather than
        # hardcoded to 1 (issue #535). The reverse loop evaluates its final,
        # decisive step at this floor — that step's full reveal writes 54-99%
        # of the reconstruction — so if training never draws it the time
        # embedding is extrapolating exactly where it matters most.
        #
        # The old ``high = max(2, high)`` plus ``randint(1, high)`` excluded
        # t=0 unconditionally, with the rationale "t=0 implies full sampling
        # (R=1)". That holds only when ``base_acceleration == 1``; the exp_11
        # cohort's step schedule realises R(0)=2, so t=0 was a genuine 2x
        # degradation the model never trained on while every validation
        # rollout ended there.
        t_low = self._min_meaningful_timestep()
        high = min(self.num_timesteps, max(t_low + 2, high))
        if high <= t_low:
            raise ConfigurationError(
                f"num_timesteps={self.num_timesteps} leaves no timestep at or above the "
                f"training floor {t_low} (min_meaningful_timestep); declare more timesteps."
            )

        # 4. Apply sampling strategy
        strategy = self.config.training.timestep_sampling_strategy or "uniform"
        if strategy not in _VALID_SAMPLING_STRATEGIES:
            raise ConfigurationError(
                f"Unknown timestep_sampling_strategy: {strategy!r}. "
                f"Must be one of {_VALID_SAMPLING_STRATEGIES}."
            )

        if strategy == "uniform":
            return torch.randint(t_low, high, (batch_size,), device=self.device).long()
        idx = torch.multinomial(
            _timestep_weights(self, strategy, t_low, high), batch_size, replacement=True
        )
        return (idx + t_low).long()

    # During evaluation, use full range or specific steps from config
    return parent()


def _timestep_weights(self, strategy: str, t_low: int, high: int) -> torch.Tensor:
    """Normalised draw weights over ``[t_low, high)``, built once per range and device.

    Every weighted strategy puts strictly positive weight on each timestep of the
    range, so no timestep the reverse loop can evaluate has zero training mass (#535).
    """
    cache = vars(self).setdefault("_timestep_weight_cache", BoundedLRUCache())
    key = (strategy, t_low, high, self.device)
    weights = cache.get(key)
    if weights is not None:
        return weights
    t_range = torch.arange(t_low, high, device=self.device, dtype=torch.float32)
    if strategy == "importance":
        # P(t) ∝ (T_max - t)^2: low timesteps (easy, ~2x accel) are ~4x more likely than
        # high ones (hard, ~32x), against catastrophic forgetting of the easy case.
        weights = (float(high) - t_range) ** 2
    elif strategy == "balanced_high_t":
        # P(t) = (1-eps)·t/Σt + eps/N keeps high-t priority without
        # starving low t; it fixed the experiment_11 R2x accel inversion. Measured on
        # the exp_11 ladder once the cap opens: P(t>=16)=0.611 vs P(t<=3)=0.044.
        eps = _BALANCED_HIGH_T_UNIFORM_FLOOR
        shifted = t_range - t_low + 1.0
        emphasis = shifted / shifted.sum()
        uniform = torch.full_like(shifted, 1.0 / shifted.numel())
        weights = (1.0 - eps) * emphasis + eps * uniform
    else:
        raise ConfigurationError(f"timestep_sampling_strategy {strategy!r} has no draw weights.")
    weights = weights / weights.sum()
    cache[key] = weights
    return weights


def q_sample(
    self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None, *, parent
) -> torch.Tensor:
    """Forward diffusion process (diffuse data).

    Corrupts the input `x_start` at timestep `t` using noise or degradation mask.
    Supports both Gaussian diffusion (additive noise) and Cold Diffusion (masking).

    Args:
        x_start: Clean input data (B, C, H, W).
        t: Timesteps (B,).
        noise: Optional noise tensor. If None, generated based on schedule.

    Returns:
        Corrupted data at timestep t.
    """
    if self._is_cold_diffusion():
        # Cold Diffusion: Degradation is undersampling (masking)

        # Safety check: Ensure x_start is 4D (B, C, H, W)
        if x_start.ndim == 5 and x_start.shape[-1] == 1:
            x_start = x_start.squeeze(-1)

        # If noise (mask) is provided, use it. Otherwise generate it.
        if noise is None:
            image_shape = (x_start.shape[-2], x_start.shape[-1])
            mask = self.mask_generator.generate_batch_masks(
                batch_size=x_start.shape[0],
                timesteps=t,
                image_shape=image_shape,
            )

            mask = mask.to(x_start.device)
            mask = self.mask_generator.expand_mask_to_channels(mask, x_start.shape[1])

            noise = mask

        # Robust shape handling for broadcasting
        if x_start.shape != noise.shape:
            if noise.shape[1] == 1 and x_start.shape[1] > 1:
                noise = noise.expand(-1, x_start.shape[1], -1, -1)

            if x_start.shape[2:] != noise.shape[2:]:
                noise = F.interpolate(noise, size=x_start.shape[2:], mode="nearest")

        # Apply degradation: x_t = x_0 * mask_t
        try:
            result = x_start * noise
        except RuntimeError as e:
            logger.error(f"[q_sample] Shape mismatch! x_start={x_start.shape}, noise={noise.shape}")
            logger.error(f"[q_sample] Timesteps shape: {t.shape}")
            raise RuntimeError(  # noqa: B904
                f"Diffusion shape mismatch: x={x_start.shape}, noise={noise.shape}. {e}"
            )

        return result
    return parent()
