"""Group DRO over the D12 groups (SPEC-LIFECYCLE-001 F7).

The inner loss is built with ``reduction="none"`` and reduced to per-group means with one
``index_add``. The group weights follow ``q <- softmax(log q + eta * L_g)`` (the exponentiated
ascent of Sagawa et al., in log space so ``eta * L_g`` cannot overflow) and the loss is
``sum_g q_g L_g``. A batch with no ``group_index`` raises, and so does an index outside
``[0, num_groups)``: ``-1`` is the out-of-vocabulary stamp, and a zero weight would silently
drop the sample. ``q`` moves only on a training step (grad enabled); a validation call
accumulates per-group sums for :meth:`GroupDROLoss.pop_worst_group_loss` instead.

Cost class: per step on device, no host sync; the range check is a host read of the loader's
CPU ``group_index`` (free) or a device-side assert when it already sits on the accelerator.
"""

import inspect
from collections.abc import Mapping

import torch
import torch.distributed as dist
from torch import nn

from spectramr.models.losses.registry import LossRegistry, register_loss

__all__ = ["GroupDROLoss", "group_sum_count"]


def group_sum_count(
    values: torch.Tensor, group_index: torch.Tensor, num_groups: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-group sum and sample count of ``values[B]`` by ``group_index[B]``; the sum is differentiable."""
    sums = values.new_zeros(num_groups).index_add(0, group_index, values)
    counts = values.new_zeros(num_groups).index_add(0, group_index, torch.ones_like(values))
    return sums, counts


@register_loss(name="group_dro", domain="agnostic")
class GroupDROLoss(nn.Module):
    """Worst-group-weighted loss; ``group_index`` is the D12 ``LongTensor[B]`` batch field."""

    def __init__(self, inner: str, num_groups: int, step_size: float) -> None:
        super().__init__()
        if num_groups < 1:
            raise ValueError(f"num_groups must be >= 1, got {num_groups}")
        if not step_size > 0:
            raise ValueError(f"step_size must be > 0, got {step_size}")
        inner_cls = LossRegistry.get_loss_class(inner)
        if inner_cls is None:
            raise ValueError(f"group_dro inner loss {inner!r} is not a registered loss")
        if "reduction" not in inspect.signature(inner_cls.__init__).parameters:
            raise ValueError(
                f"group_dro inner loss {inner!r} has no `reduction` argument, so it cannot be "
                "reduced per group"
            )
        self.inner_name = inner
        self.num_groups = int(num_groups)
        self.step_size = float(step_size)
        self.inner: nn.Module | None = None
        self.register_buffer("q", torch.full((self.num_groups,), 1.0 / self.num_groups))
        # Validation accumulators: not in the checkpoint, reset by pop_worst_group_loss.
        self.register_buffer("eval_sum", torch.zeros(self.num_groups), persistent=False)
        self.register_buffer("eval_count", torch.zeros(self.num_groups), persistent=False)

    def build_inner(self) -> nn.Module:
        """Create the inner loss with ``reduction="none"``."""
        self.inner = LossRegistry.create(self.inner_name, reduction="none")
        return self.inner

    def _checked_index(self, group_index: torch.Tensor, rows: int) -> torch.Tensor:
        if tuple(group_index.shape) != (rows,):
            raise ValueError(
                f"group_index has shape {tuple(group_index.shape)}, the batch has {rows} rows"
            )
        if group_index.device.type == "cpu":
            if bool(((group_index < 0) | (group_index >= self.num_groups)).any()):
                raise ValueError(
                    f"group_index holds values outside [0, {self.num_groups}) (-1 is the "
                    "out-of-vocabulary stamp): group_dro refuses to drop or misfile a sample"
                )
        else:
            torch._assert_async(((group_index >= 0) & (group_index < self.num_groups)).all())
        return group_index.to(self.q.device, torch.long)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        group_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``sum_g q_g L_g``; on a training step ``q`` is updated first."""
        if group_index is None:
            raise ValueError(
                "group_dro needs the batch's group_index; declare data.groups so the loader "
                "stamps it, and use a strategy that forwards it to the loss"
            )
        if self.inner is None:
            self.build_inner().to(prediction.device)
        index = self._checked_index(group_index, prediction.shape[0])
        raw = self.inner(prediction, target)
        if raw.ndim == 0:
            raise ValueError(
                f"inner loss {self.inner_name!r} returned a scalar at reduction='none'"
            )
        per_sample = raw.reshape(raw.shape[0], -1).mean(dim=1)
        sums, counts = group_sum_count(per_sample, index, self.num_groups)
        if not torch.is_grad_enabled():
            self.eval_sum += sums
            self.eval_count += counts
        elif self.training:
            self._step_q(sums.detach(), counts)
        return (self.q * sums / counts.clamp_min(1.0)).sum()

    @torch.no_grad()
    def _step_q(self, sums: torch.Tensor, counts: torch.Tensor) -> None:
        stats = torch.stack([sums, counts])
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            # q is a replica on every rank: step it on the pooled batch.
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        mean = stats[0] / stats[1].clamp_min(1.0)
        self.q.copy_(torch.softmax(self.q.log() + self.step_size * mean, dim=0))

    @torch.no_grad()
    def pop_worst_group_loss(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Worst per-group mean inner loss of the validation pass and its group, then reset.

        Pools across ranks first, so every rank must call, whatever it scored. The loss is NaN
        when no group was scored. Both results stay on the device.
        """
        stats = torch.stack([self.eval_sum, self.eval_count])
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        populated = stats[1] > 0
        mean = torch.where(populated, stats[0] / stats[1].clamp_min(1.0), -torch.inf)
        worst, group = mean.max(dim=0)
        worst = torch.where(populated.any(), worst, torch.nan)
        self.eval_sum.zero_()
        self.eval_count.zero_()
        return worst, group

    def loss_state_dict(self) -> dict[str, torch.Tensor]:
        """The group weights, for the strategy checkpoint (a parameterless module is not saved)."""
        return {"q": self.q.detach().clone()}

    def load_loss_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """Restore :meth:`loss_state_dict`; a missing key or another group count raises."""
        if "q" not in state:
            raise RuntimeError("group_dro state lacks 'q'.")
        if tuple(state["q"].shape) != tuple(self.q.shape):
            raise RuntimeError(
                f"group_dro state q has shape {tuple(state['q'].shape)}, the live loss "
                f"{tuple(self.q.shape)}: another num_groups."
            )
        self.q.copy_(state["q"].to(self.q.device, self.q.dtype))
