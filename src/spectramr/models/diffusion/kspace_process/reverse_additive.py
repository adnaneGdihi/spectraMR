"""The legacy additive reverse loop (Bansal Algorithm 2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from spectramr.models.diffusion.reverse_integrity import check_step

if TYPE_CHECKING:
    from torch import Tensor


@torch.no_grad()
def sample_additive(
    self,
    measurement: Tensor,
    mask: Tensor | None,
    timestep_schedule: list[int],
    return_trajectory: bool = False,
) -> Tensor | tuple[Tensor, list[Tensor]]:
    """Bansal Algorithm-2 loop (``reverse_mode='additive'``), one ``p_sample`` per step."""
    device = measurement.device
    B = measurement.shape[0]
    x = measurement.clone()
    trajectory = [x] if return_trajectory else None
    # The same support the freeze loops fall back to when no mask is passed.
    mask = self._observed_support(measurement, mask, 1e-8)
    if self.integrity_check != "off":
        ceil = self._magnitude_ceiling(measurement, mask, 1e-8)
    support = mask.amax(dim=-3, keepdim=True)
    for step, t_idx in enumerate(timestep_schedule):
        t = torch.full((B,), t_idx, device=device, dtype=torch.long)
        t_next = (
            torch.full((B,), timestep_schedule[step + 1], device=device, dtype=torch.long)
            if step + 1 < len(timestep_schedule)
            else None
        )
        x = self.p_sample(
            x, t, measurement, mask, t_next=t_next, support=support, is_final=t_idx <= 0
        )
        if t_idx > 0:
            t_prev = torch.clamp(t - 1, min=0) if t_next is None else t_next
            grown = self._recovered_mask(t, t_prev, tuple(x.shape[-2:]), device)
            support = torch.clamp(support + grown.amax(dim=-3, keepdim=True), max=1.0)
        if self.integrity_check != "off":
            check_step(self, x, measurement, mask, step=step, t=t_idx, ceil=ceil)

        if return_trajectory:
            trajectory.append(x.clone())

    # The additive loop skips nothing, so every scheduled step is a model
    # call and the tail of the schedule is the terminal one.
    self.last_effective_steps = len(timestep_schedule)
    self.last_skipped_steps = 0
    self.last_terminal_step = timestep_schedule[-1] if timestep_schedule else None

    if return_trajectory:
        return x, trajectory
    return x
