"""The replace-and-freeze reverse loop with a hard-pinned observed support."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.kspace_process.magnitude_ceiling import (
    clamp_to_magnitude_ceiling,
    measured_write_ceiling,
)
from spectramr.models.diffusion.kspace_process.reverse_noise import inject_reverse_step_noise
from spectramr.models.diffusion.kspace_process.reverse_rules import step_is_inert
from spectramr.models.diffusion.reveal_plan import plan_reveals
from spectramr.models.diffusion.reverse_integrity import check_coverage, check_step

if TYPE_CHECKING:
    from torch import Tensor

logger = logging.getLogger(__name__)


@torch.no_grad()
def sample_replace_freeze(
    self,
    measurement: Tensor,
    mask: Tensor | None,
    timestep_schedule: list[int],
    return_trajectory: bool = False,
) -> Tensor | tuple[Tensor, list[Tensor]]:
    """Corrected monotone-infill reverse loop (``reverse_mode='replace_freeze'``).

    Each revealed coefficient is written exactly ONCE from the x0 estimate
    (hard-DC'd on the observed support, then magnitude-bounded) and then
    FROZEN; reveals come from the NEXT SCHEDULED level so the revealed bands
    tile the full support (fixes the additive loop's strided ``t-1``
    skip/re-hit). The observed support is hard-pinned to ``measurement``
    every step, and every written magnitude is capped at
    ``reverse_clip_ratio × max|observed|`` — a per-sample constant fixed over
    the whole trajectory, which provably bounds the output and removes the
    inference-only blow-up.
    """  # noqa: RUF002
    device = measurement.device
    B = measurement.shape[0]
    eps = 1e-8
    n = len(timestep_schedule)

    x = measurement.clone()

    # Observed support (exact, frozen).
    obs = self._observed_support(measurement, mask, eps)

    # Per-sample magnitude ceiling from the measured coefficients, FIXED over
    # the trajectory: max|written| ≤ ratio · max|observed| ⇒ ‖x‖∞ bounded.
    ceil = self._magnitude_ceiling(measurement, obs, eps)
    write_ceil = measured_write_ceiling(
        ceil, measurement, obs.amax(dim=-3, keepdim=True) > 0, "hard"
    )

    committed = obs.clone()
    trajectory = [x.clone()] if return_trajectory else None
    # ``committed`` is seeded with ``obs`` here, so the plan needs no obs term.
    plan = plan_reveals(self, timestep_schedule, committed, torch.zeros_like(obs), x, B, device)

    skipped = 0
    terminal: int | None = None
    for i, t_idx in enumerate(timestep_schedule):
        # Skip provably-inert steps (issue #535). This variant hard-pins the
        # observed support unconditionally, so a step that reveals nothing
        # leaves ``x`` bit-for-bit unchanged.
        if step_is_inert("hard", "per_step", bool(plan.active[i]), False):
            skipped += 1
            if return_trajectory:
                trajectory.append(x.clone())
            continue

        t = torch.full((B,), t_idx, device=device, dtype=torch.long)
        terminal = t_idx
        # ``committed`` was seeded with ``obs``, so it is the whole support of x.
        x0 = self.denoise(x, t, committed)

        # Hard, idempotent data consistency on the observed support.
        x0 = x0 * (1.0 - obs) + measurement * obs

        # C6: optional reverse-step noise — after DC, off the observed
        # support, BEFORE the clamp so the boundedness proof still holds.
        # (Skipped inert steps above make no model call and hence no draw,
        # so their bit-for-bit no-op justification survives σ>0.)  # noqa: RUF003
        if self.sampler_sigma > 0:
            x0 = inject_reverse_step_noise(
                x0, self.sampler_sigma, self._active_sampler_generator(), exclude_support=obs
            )

        # Radial, phase-preserving (#1281); the hard-pinned support is left alone (#2310).
        x0 = clamp_to_magnitude_ceiling(x0, write_ceil, eps)

        # Reveal newly-uncovered lines, write once, then freeze. On the FINAL
        # step reveal EVERY remaining line: the reconstruction target is fully
        # sampled, but ``q_sample(x0, t=0)`` returns the base-acceleration mask
        # (support 1/base_acceleration), so relying on it leaves
        # 1 - 1/base_acceleration of k-space permanently zero
        # (base_acceleration=2.0 => 50% dropped => a hard low-pass "DC blob";
        # see docs/experiment_11_kspace_cold_diffusion.rst). The revealed lines
        # carry the model's own (full-target-supervised) prediction, never the
        # measurement, so this does not leak ground truth.
        # The skip gate and the write read the same plan, so they cannot disagree.
        reveal = plan.reveal(i, committed.dtype)
        x = x * (1.0 - reveal) + x0 * reveal
        check_step(
            self,
            x,
            measurement,
            obs,
            step=i,
            t=t_idx,
            ceil=ceil,
            reveal=reveal,
            committed=committed,
        )
        committed = torch.clamp(committed + reveal, max=1.0)

        if return_trajectory:
            trajectory.append(x.clone())

    check_coverage(self, committed, obs)
    if skipped:
        logger.info(
            "cold reverse loop: %d of %d scheduled steps were inert (no reveal) "
            "and were skipped; %d model call(s) actually ran",
            skipped,
            n,
            n - skipped,
        )
    self.last_effective_steps = n - skipped
    self.last_skipped_steps = skipped
    self.last_terminal_step = terminal

    if return_trajectory:
        return x, trajectory
    return x
