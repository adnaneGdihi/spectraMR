"""The reverse sampling entry point and its noise stream."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import torch

from spectramr.models.diffusion.kspace_process.modes import _check_seed_offset, member_generator
from spectramr.models.diffusion.kspace_process.reverse_dispatch import (
    _REVERSE_LOOPS,
    reverse_loop_key,
)
from spectramr.models.diffusion.reverse_freeze import freezes_call
from spectramr.models.layers.complex_conv import fixed_complex_weights

if TYPE_CHECKING:
    from torch import Tensor


def reverse_stats(self) -> dict[str, Any]:
    """What the last :meth:`sample` call ran, for the validation record.

    ``reverse_mode`` rides along because a consumer reasoning about WHICH
    step wrote a coefficient needs to know whether steps write once and
    freeze. Reading it off the sampler object would work and is what a
    caller reached for first; carrying it here keeps one transport for "what
    the last sample call did" instead of two.
    """
    return {
        "effective_steps": self.last_effective_steps,
        "skipped_steps": self.last_skipped_steps,
        "terminal_timestep_called": self.last_terminal_step,
        "schedule": list(self.last_schedule),
        "reverse_mode": str(self.reverse_mode),
        "frozen": self.last_frozen,
        "integrity_check": self.integrity_check,
        "integrity_steps_verified": self.last_integrity_steps_verified,
        "band_divisor_max": (
            None if self.last_band_divisor_max is None else float(self.last_band_divisor_max)
        ),
        "decay_slope": (None if self.last_decay_slope is None else float(self.last_decay_slope)),
        "decay_unfitted": (
            None if self.last_decay_unfitted is None else int(self.last_decay_unfitted)
        ),
        "clip_bind_fraction": (
            None if self.last_clip_bind_fraction is None else float(self.last_clip_bind_fraction)
        ),
        "projection_rejected_steps": (
            None if self.last_projection_rejected is None else int(self.last_projection_rejected)
        ),
        "step_telemetry": (None if self.step_recorder is None else self.step_recorder.publish()),
        "reverse_physics": dataclasses.asdict(self.physics),
    }


def _reseed_sampler_generator(self, seed_offset: int = 0) -> None:
    """Drop the noise generator so the next draw starts a fresh stream.

    Called at every ``sample()`` entry: per-call reseeding makes the sampler
    a deterministic function of (measurement, mask, sampler_seed) — exactly
    the C6 contract — and gives every validation image the same noise
    realization, which the C7 conformal calibration relies on.

    ``seed_offset`` names one member of a multi-sample ensemble: the next
    stream is seeded with ``sampler_seed + seed_offset``, so member ``i`` is
    a deterministic function of (measurement, mask, sampler_seed, i) and two
    members never replay the same noise. Offset 0 is the legacy stream, so a
    caller that never passes it is bit-for-bit unchanged. With
    ``sampler_seed=None`` every stream is drawn from entropy and the offset
    has nothing to shift.
    """
    _check_seed_offset(seed_offset)
    self._sampler_seed_offset = seed_offset
    self._sampler_generator = None


def _active_sampler_generator(self) -> torch.Generator:
    """The (lazily created, stored) CPU generator for reverse-step noise.

    Create-once-and-store per trajectory — NOT per step. Reseeding inside
    each ``p_sample`` call would replay the identical noise tensor at every
    timestep (correlated across steps, silently wrong); here the stream
    advances step to step and only ``_reseed_sampler_generator`` resets it.
    """
    if self._sampler_generator is None:
        self._sampler_generator = member_generator(self.sampler_seed, self._sampler_seed_offset)
    return self._sampler_generator


@torch.no_grad()
@fixed_complex_weights()
def sample(
    self,
    measurement: Tensor,
    mask: Tensor,
    return_trajectory: bool = False,
    start_timestep: int | None = None,
    seed_offset: int = 0,
    measured_lines: Tensor | None = None,
) -> Tensor | tuple[Tensor, list[Tensor]]:
    """Full reverse diffusion sampling.

    ``measured_lines`` (``[B, N]``) are the lines each sample acquired; every
    rung mask of the reverse loop then counts R over them, as the forward
    process that built ``measurement`` did (#2160). None keeps full support.

    Args:
        measurement: Acquired k-space [B, C, H, W]
        mask: Sampling mask [B, 1, H, W]
        return_trajectory: If True, return all intermediate states
        start_timestep: Timestep the measurement is actually degraded AT, i.e.
            the head of the reverse trajectory. ``None`` keeps the legacy
            ``num_timesteps - 1`` head, which is only correct for a
            measurement at MAX acceleration. Cascading validation evaluates
            several rungs against the SAME schedule, so every rung below the
            top used to replay the fully-degraded trajectory: at R=2 the
            measurement sits at t=1 and the 27 steps above it cannot write
            anything (their ``mask_next`` is inside the observed support), so
            they were pure overhead. Pass the rung's own timestep and the
            schedule starts where the data actually is.

        seed_offset: Ensemble member index (``>= 0``). Seeds this call's
            noise stream with ``sampler_seed + seed_offset`` so the N members
            of a validation ensemble draw distinct, individually reproducible
            noise (``validation.sampling.ensemble_samples``). 0 (default) is
            the stream every single-sample call has always used.

    Returns:
        x_0: Reconstructed k-space [B, C, H, W]
        trajectory: Optional list of intermediate states

    Raises:
        ValueError: If ``start_timestep`` falls outside
            ``[min_meaningful_timestep(), num_timesteps - 1]``. Below the
            floor is rejected rather than clamped because ``torch.linspace``
            ASCENDS for an inverted range, and the ``sorted(..., reverse=True)``
            normalisation below would then reinstate timesteps ABOVE the
            requested head — silently restoring the very trajectory the
            caller asked to skip (non-negotiable 3: no silent fallbacks).
    """
    # C6: fresh noise stream per call — same (measurement, mask, seed) in,
    # same reconstruction out, regardless of how many samples ran before.
    self._reseed_sampler_generator(seed_offset)
    self.last_integrity_steps_verified = 0
    self.last_band_divisor_max = None
    self.last_decay_slope = None
    self.last_decay_unfitted = None
    self.last_projection_rejected = None
    self.last_clip_bind_fraction = None
    self.step_recorder = None
    self.measured_lines = measured_lines

    # The schedule stops at the process floor: training never draws a lower t (#535), and
    # the last step reveals every remaining coefficient whatever its t.
    self.last_frozen = False
    steps = self.sampling_steps
    t_floor = self.process.min_meaningful_timestep()
    t_head = self.num_timesteps - 1 if start_timestep is None else int(start_timestep)
    if not t_floor <= t_head <= self.num_timesteps - 1:
        raise ValueError(
            f"start_timestep={t_head} is outside the meaningful reverse range "
            f"[{t_floor}, {self.num_timesteps - 1}] for this process "
            f"(base_acceleration gives min_meaningful_timestep()={t_floor}). "
            "Pass the timestep the measurement is degraded at, or None for the "
            "fully-degraded head."
        )
    timestep_schedule = torch.linspace(t_head, t_floor, steps + 1).long().tolist()

    # Ensure unique and strictly decreasing
    timestep_schedule = sorted(set(timestep_schedule), reverse=True)

    # Published for the validation record: the reveal partition is defined
    # by this schedule, and re-deriving it downstream would be a second
    # owner of it (non-negotiable 17).
    self.last_schedule = list(timestep_schedule)

    # At or above reverse_freeze_from_acceleration a revisiting mode writes once.
    self.last_frozen = freezes_call(self, timestep_schedule)
    loop = _REVERSE_LOOPS[reverse_loop_key(self.reverse_mode, self.last_frozen)]
    # A DC layer with a trajectory-level state (the Wiener gain) fits it once here.
    dc_layer = self._model_dc_layer()
    begin = getattr(dc_layer, "begin_trajectory", None)
    if begin is not None:
        begin()
    try:
        result = loop(self, measurement, mask, timestep_schedule, return_trajectory)
    finally:
        if begin is not None:
            dc_layer.end_trajectory()
    # ``denoise`` zeroes the never-acquired lines of each estimate, but reverse-step noise
    # is drawn after it, so the output is projected as well.
    acquirable = self.acquirable_plane(tuple(measurement.shape[-2:]))
    if acquirable is None:
        return result
    acquirable = acquirable.to(device=measurement.device, dtype=measurement.real.dtype)
    if return_trajectory:
        out, trajectory = result
        return out * acquirable, [state * acquirable for state in trajectory]
    return result * acquirable
