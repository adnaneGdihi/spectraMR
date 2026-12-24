"""Step 4 of the bounded reverse loops: the decay bin divisor and the magnitude clamp."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.reverse_decay_bound import (
    bound_bins_by_decay,
    unmeasured_decay_bins,
)
from spectramr.models.diffusion.reverse_integrity import check_bounded_mean

if TYPE_CHECKING:
    from torch import Tensor

    from spectramr.models.diffusion.kspace_process import PhysicsInformedColdDiffusion
    from spectramr.models.diffusion.reverse_hooks import ReverseContext


def _step_noise(sampler: PhysicsInformedColdDiffusion, x0: Tensor, obs: Tensor) -> Tensor:
    from spectramr.models.diffusion.kspace_process import inject_reverse_step_noise

    return inject_reverse_step_noise(
        x0, sampler.sampler_sigma, sampler._active_sampler_generator(), exclude_support=obs
    )


def bound_estimate(
    sampler: PhysicsInformedColdDiffusion,
    x0: Tensor,
    obs: Tensor,
    ctx: ReverseContext,
    eps: float,
    *,
    step: int,
) -> Tensor:
    """Step 4: the decay bin divisor, then the clamp to ``write_ceil``; step 3 under ``after_bound``.

    ``step`` is the schedule index of the call, the key of its telemetry row.
    """
    from spectramr.models.diffusion.kspace_process import (
        binding_stats_from_mask,
        ceiling_bind_mask,
        clamp_to_magnitude_ceiling,
    )

    recorder = sampler.step_recorder
    if ctx.decay is not None:
        x0, divisor = bound_bins_by_decay(
            x0,
            ctx.decay,
            obs,
            ratio=sampler.reverse_clip_ratio,
            log_scaled=sampler.kspace_log_scaled,
            eps=eps,
            acquirable=ctx.acquirable,
        )
        if recorder is not None:
            bounded_bins = unmeasured_decay_bins(obs, x0, ctx.decay.axis, ctx.acquirable)
            recorder.envelope(divisor, bounded_bins, step=step)
    # The largest share of bounded coefficients any step's clamp lowered, kept on device.
    binds, bounded, ratio = ceiling_bind_mask(x0, ctx.write_ceil, eps)
    fraction, overshoot = binding_stats_from_mask(binds, bounded, ratio)
    sampler.last_call_clip_stats = (fraction, overshoot)
    held = sampler.last_clip_bind_fraction
    sampler.last_clip_bind_fraction = fraction if held is None else torch.maximum(held, fraction)
    if recorder is not None:
        recorder.clamp(binds, bounded, step=step)
    x0 = clamp_to_magnitude_ceiling(x0, ctx.write_ceil, eps)
    if sampler.sampler_sigma > 0 and sampler.physics.noise_order == "after_bound":
        check_bounded_mean(sampler, x0, obs, ctx.ceil)
        x0 = _step_noise(sampler, x0, obs)
    return x0
