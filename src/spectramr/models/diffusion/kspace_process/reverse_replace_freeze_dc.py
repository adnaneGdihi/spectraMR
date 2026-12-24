"""The replace-and-freeze reverse loop whose observed support follows dc_method."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.kspace_process.reverse_rules import (
    step_is_inert,
    terminal_overwrite,
)
from spectramr.models.diffusion.reveal_plan import plan_reveals
from spectramr.models.diffusion.reverse_hooks import call_operators, prepare_reverse
from spectramr.models.diffusion.reverse_integrity import check_coverage, check_step

if TYPE_CHECKING:
    from torch import Tensor

logger = logging.getLogger(__name__)


@torch.no_grad()
def sample_replace_freeze_dc(
    self,
    measurement: Tensor,
    mask: Tensor | None,
    timestep_schedule: list[int],
    return_trajectory: bool = False,
) -> Tensor | tuple[Tensor, list[Tensor]]:
    """Monotone-infill reverse loop that HONORS ``dc_method`` on observed lines.

    Same reveal-once-then-freeze machinery as ``_sample_replace_freeze`` for the
    UNobserved support, but the observed support is updated EVERY step with the
    configured data consistency (``dc_method``) instead of being hard-frozen at
    the raw measurement. A soft / adaptive / noise-adaptive ``dc_method`` can
    thus DENOISE the measured k-space lines (e.g. low-field super-resolution)
    while the fixed magnitude clamp still bounds the output. ``dc_method='hard'``
    reproduces ``replace_freeze`` (observed lines == measurement).

    Boundedness/stability: the observed update blends each step's FRESH model
    estimate with the fixed ``measurement``, so the final measured bins carry the
    DC layer's one-step share of it (``lam / (1 + lam)`` for soft DC), not an
    iterated contraction toward it. The phase-preserving
    magnitude clamp to ``ceil = reverse_clip_ratio × max|observed|`` (fixed over
    the trajectory) is applied AFTER it, so the output stays bounded by ``ceil``
    for every ``dc_method``.
    """  # noqa: RUF002
    device = measurement.device
    B = measurement.shape[0]
    eps = 1e-8
    n = len(timestep_schedule)

    x = measurement.clone()

    obs = self._observed_support(measurement, mask, eps)
    ctx = prepare_reverse(self, measurement, obs, eps=eps)
    ceil = ctx.ceil

    # Observed lines are OWNED by the per-step DC update (not the reveal path),
    # so seed ``committed`` with zeros and gate reveals away from ``obs``.
    committed = torch.zeros_like(obs)
    trajectory = [x.clone()] if return_trajectory else None
    plan = plan_reveals(self, timestep_schedule, committed, obs, x, B, device)

    skipped = 0
    terminal: int | None = None
    for i, t_idx in enumerate(timestep_schedule):
        # Skip provably-inert steps (issue #535). When a step reveals nothing
        # AND dc_method is hard, its whole effect is
        # ``x <- x*(1-obs) + measurement*obs`` on a support already equal to
        # ``measurement`` — bit-for-bit identical to x. At R=2 the observed
        # support covers every mask_next, so 19 of 21 steps were exact no-ops:
        # the model was called 21 times and 19 outputs were discarded. Their
        # cost is real (~90% of validation compute) and their presence made a
        # single-shot reconstruction look like a 20-step trajectory.
        overwrite = terminal_overwrite(self.reverse_mode, self.last_frozen, i + 1 == n)
        if step_is_inert(self.dc_method, self.physics.reverse_dc, bool(plan.active[i]), overwrite):
            skipped += 1
            if return_trajectory:
                trajectory.append(x.clone())
            continue

        t = torch.full((B,), t_idx, device=device, dtype=torch.long)
        terminal = t_idx
        # Training pairs a rung's support with the measurement on it; the state's
        # observed bins hold the previous step's DC output instead.
        x_in = (
            x * (1.0 - obs) + measurement * obs
            if self.physics.observed_input == "measurement"
            else x
        )
        x0 = self.denoise(x_in, t, torch.clamp(obs + committed, max=1.0))

        # DC, projection and reverse-step noise, then the phase-preserving
        # clamp last so the bound holds for every dc_method and sigma (#1281).
        where = f"{self.reverse_mode} step {i} (t={t_idx})"
        x0 = call_operators(self, x0, measurement, obs, ctx, eps, step=i, where=where)

        # Reveal UNobserved lines, write once, freeze (observed lines are
        # owned by the DC update above). On the FINAL step reveal EVERY
        # remaining unobserved line: the reconstruction target is fully
        # sampled, but ``q_sample(x0, t=0)`` returns only the
        # base-acceleration mask (support 1/base_acceleration), so relying on
        # it leaves 1 - 1/base_acceleration of k-space permanently zero
        # (base_acceleration=2.0 => 50% => a hard low-pass "DC blob"; see
        # docs/experiment_11_kspace_cold_diffusion.rst). Filled with the
        # model's own (full-target-supervised) prediction, never the
        # measurement, so no ground-truth leak.
        reveal = plan.reveal(i, committed.dtype)
        # Observed support (re-blended each step) + freshly revealed lines.
        if overwrite:
            unobserved = self.open_plane(obs)
            own = torch.clamp(unobserved + obs, 0.0, 1.0)
            if self.step_recorder is not None:
                self.step_recorder.regret(x0, x, plan.first, unobserved, step=i)
        else:
            own = torch.clamp(reveal + obs, 0.0, 1.0)
        x = x * (1.0 - own) + x0 * own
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
            trust_radius=ctx.trust_radius,
        )
        committed = torch.clamp(committed + reveal, max=1.0)

        if return_trajectory:
            trajectory.append(x.clone())

    check_coverage(self, committed, obs)
    if skipped:
        logger.info(
            "cold reverse loop: %d of %d scheduled steps were inert (no reveal "
            "under hard DC) and were skipped; %d model call(s) actually ran",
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
