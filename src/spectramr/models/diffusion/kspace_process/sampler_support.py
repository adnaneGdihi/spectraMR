"""The supports and the magnitude ceiling a reverse step reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.kspace_process.magnitude_ceiling import (
    apply_ceiling_ratio,
    band_local_magnitude_ceiling,
)
from spectramr.models.diffusion.kspace_process.paired import paired_magnitude

if TYPE_CHECKING:
    from torch import Tensor


def _observed_support(self, measurement: Tensor, mask: Tensor | None, eps: float) -> Tensor:
    """Observed support: the sampling mask, else the nonzero measurement coefficients.

    Observation is a property of the COEFFICIENT, not of Re and Im
    separately: an observed coefficient whose imaginary part happens to be 0
    must not be treated as half-unobserved (that would leave the model's Im in
    place under hard DC). Pair, test, expand back.
    """
    if mask is not None:
        return (mask > 0).float()
    _obs_pair = (paired_magnitude(measurement) > eps).float()
    return _obs_pair if torch.is_complex(measurement) else _obs_pair.repeat_interleave(2, dim=-3)


def _magnitude_ceiling(self, measurement: Tensor, obs: Tensor, eps: float) -> Tensor:
    """Per-coefficient magnitude ceiling for written predictions.

    ``global_max`` is the legacy per-sample constant
    ``reverse_clip_ratio * max|observed|``. Because ``max|observed|`` is the
    k-space DC peak (~37x the RMS coefficient on this data), a ratio near 1
    permits every unobserved coefficient to be written at ~48 sigma — a bound
    that bounds nothing that matters. ``band_local`` references each
    coefficient to its own radial frequency band instead (issue #536).
    """
    if self.clip_reference == "band_local":
        return band_local_magnitude_ceiling(
            measurement * obs,
            self.reverse_clip_ratio,
            eps=eps,
            log_scaled=self.kspace_log_scaled,
        )
    # TRUE complex modulus over the observed support. ``obs`` is per-channel
    # and the modulus is per-COEFFICIENT, so the mask is paired down the same
    # way; a coefficient counts as observed when its (Re, Im) pair is.
    mag = paired_magnitude(measurement)
    # ``obs`` reaches here in one of three shapes and only ONE of them needs
    # pairing:
    #   * 1 channel  -- the sampling mask, already channel-broadcast;
    #   * C channels, complex measurement -- matches ``mag`` as-is;
    #   * C channels, real-stacked measurement -- pair down to C//2.
    # Pairing a 1-channel mask would raise on the odd channel count, which is
    # exactly what the replace_freeze suite caught.
    if obs.shape[-3] == 1 or torch.is_complex(measurement):
        obs_paired = obs > 0
    else:
        obs_paired = paired_magnitude(obs) > 0
    reduce_dims = tuple(range(1, mag.dim()))
    ref = (mag * obs_paired).amax(dim=reduce_dims, keepdim=True).clamp_min(eps)
    return apply_ceiling_ratio(ref, self.reverse_clip_ratio, self.kspace_log_scaled)


def _reveal_support(
    self,
    i: int,
    timestep_schedule: list[int],
    committed: Tensor,
    obs: Tensor,
    x: Tensor,
    batch: int,
    device: torch.device,
) -> Tensor:
    """Which coefficients reverse step ``i`` writes.

    The single owner of the reveal arithmetic. ``reveal_plan.plan_reveals``
    walks it over the schedule before the loop, and the loop both skips and
    writes from that plan, so the skip gate and the write cannot disagree
    about a step (non-negotiable 17).

    The terminal step takes every remaining unobserved coefficient the scanner
    could have acquired: the reconstruction target is fully sampled there. Lines
    outside ``measured_lines`` were never acquired and are zero in the target, so
    they keep the measurement's zeros instead of the model's estimate.
    """
    n = len(timestep_schedule)
    if i + 1 >= n:
        return (1.0 - committed) * self.open_plane(obs)
    key_t = timestep_schedule[i + 1]
    key_mask = self.process.cascade_batch_masks(
        torch.full((batch,), key_t, device=device, dtype=torch.long),
        tuple(x.shape[-2:]),
        device,
        acquired=self.measured_lines,
    )
    return torch.clamp(key_mask.float() * (1.0 - committed) * (1.0 - obs), 0.0, 1.0)


def open_plane(self, obs: Tensor) -> Tensor:
    """The unmeasured coefficients of ``obs`` that the scanner could have acquired."""
    unmeasured = 1.0 - obs
    acquirable = self.acquirable_plane(tuple(obs.shape[-2:]))
    return unmeasured if acquirable is None else unmeasured * acquirable.to(unmeasured.dtype)


def acquirable_plane(self, shape: tuple[int, int]) -> Tensor | None:
    """``[B, 1, H, W]`` float plane of ``measured_lines``, or ``None`` when undeclared."""
    if self.measured_lines is None:
        return None
    from spectramr.models.diffusion.acquired_line_budget import lines_to_plane

    return lines_to_plane(self.measured_lines, shape, self.process.line_dim)
