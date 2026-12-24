r"""Acquirable-bin complex L1 in linear k-space, equalised per ring and rung (loss v4, P1.3).

Each cell :math:`(s, j)` of rung :math:`s` and ring :math:`j` (the five bins of
:data:`~spectramr.core.metrics.ring_power.RING_PARTITION`) holds the mean coil-summed
residual :math:`e_{s,j} = \operatorname{mean}_{b \in (s,j)} \sum_c |\hat k_{b,c} - t_{b,c}|`
over the acquirable bins of the batch samples drawn at rung :math:`s`. The loss is

.. math::

    \mathcal L = \frac{1}{|\mathcal C|} \sum_{(s,j) \in \mathcal C}
        \frac{e_{s,j}}{\operatorname{sg}(v_{s,j})},

over the cells :math:`\mathcal C` the batch populates, where :math:`v` is a stop-gradient
EMA of :math:`e`. Every populated ring of a rung counts once, whatever its bin count, so the
directional gradient share of each ring is about 1 once the EMA has settled; a cell seen for
the first time is normalised by its own value and reads exactly 1.

It reads about 1 by construction (a first-seen cell is exactly 1), so its validation value
carries little quality signal and must not select checkpoints; that is the held-out judge's.

The loss acts on linear k-space: ``requires_linear_kspace`` makes the
:class:`~spectramr.infrastructure.training.builders.loss_builder.LossBuilder` refuse an arm
whose data path is ``log1p``-compressed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition
from spectramr.models.losses.complex_losses import ComplexL1Loss
from spectramr.models.losses.registry import register_loss

__all__ = ["RingRungNormalizedL1Loss"]

_NAME = "ring_rung_normalized_l1"
_RINGS = len(RING_PARTITION)
#: Floor of a normaliser, so a cell whose residual is exactly 0 divides to 0, not NaN.
_TINY = 1e-12


@register_loss(name="ring_rung_normalized_l1", domain="kspace")
class RingRungNormalizedL1Loss(nn.Module):
    """``complex_l1`` on acquirable bins, divided per ring x rung cell by a stop-gradient EMA."""

    requires_linear_kspace: ClassVar[bool] = True

    def __init__(self, *, num_rungs: int, ema_decay: float) -> None:
        """Build the loss.

        Args:
            num_rungs: The ladder length T; ``timesteps`` must lie in ``[0, T)``.
            ema_decay: EMA decay ``d`` of the normaliser, in ``(0, 1)``.

        Raises:
            ValueError: ``num_rungs`` is not a positive integer or ``ema_decay`` is outside (0, 1).
        """
        super().__init__()
        if isinstance(num_rungs, bool) or not isinstance(num_rungs, int) or num_rungs < 1:
            raise ValueError(f"{_NAME}: num_rungs must be an int >= 1, got {num_rungs!r}.")
        if isinstance(ema_decay, bool) or not isinstance(ema_decay, (int, float)):
            raise ValueError(f"{_NAME}: ema_decay must be a float, got {ema_decay!r}.")
        if not 0.0 < float(ema_decay) < 1.0:
            raise ValueError(f"{_NAME}: ema_decay must lie in (0, 1), got {ema_decay!r}.")
        self.num_rungs = num_rungs
        self.ema_decay = float(ema_decay)
        self.inner = ComplexL1Loss(reduction="none", restrict_to_acquired=True)
        self.register_buffer("v", torch.zeros(num_rungs, _RINGS, dtype=torch.float32))
        self.register_buffer("count", torch.zeros(num_rungs, _RINGS, dtype=torch.float32))
        self._ring_cache: dict[tuple[int, int, torch.device], Tensor] = {}

    def forward(
        self,
        input: Tensor,
        target: Tensor,
        *,
        acquired: Tensor | None = None,
        timesteps: Tensor | None = None,
    ) -> Tensor:
        """Normalised loss of per-coil k-space ``input`` against ``target``.

        Args:
            input: ``[B, 2C, H, W]`` real (re/im interleaved) or ``[B, C, H, W]`` complex k-space.
            target: Same shape as ``input``.
            acquired: ``[B, 1, H, W]`` plane of the lines the scanner wrote.
            timesteps: ``[B]`` integer rung indices in ``[0, num_rungs)``.

        Raises:
            ValueError: ``acquired`` or ``timesteps`` is missing, or the shapes disagree.
        """
        if acquired is None:
            raise ValueError("ring_rung_normalized_l1 needs the acquired plane (`acquired`).")
        if timesteps is None:
            raise ValueError("ring_rung_normalized_l1 needs integer rung indices (`timesteps`).")
        if input.shape != target.shape:
            raise ValueError(
                f"ring_rung_normalized_l1: input {tuple(input.shape)} and target "
                f"{tuple(target.shape)} differ; it refuses to repeat or slice coils."
            )
        batch = input.shape[0]
        rung = timesteps.reshape(-1)
        if rung.numel() != batch or rung.is_floating_point() or rung.is_complex():
            raise ValueError(
                "ring_rung_normalized_l1 needs integer rung indices, one per sample; got "
                f"{rung.dtype} with {rung.numel()} entries for a batch of {batch}."
            )
        torch._assert_async(
            ((rung >= 0) & (rung < self.num_rungs)).all(),
            f"ring_rung_normalized_l1: a timestep lies outside [0, {self.num_rungs}).",
        )
        residual = self.inner(input, target, acquired=acquired)
        height, width = residual.shape[-2:]
        cells = self.num_rungs * _RINGS
        with torch.autocast(device_type=residual.device.type, enabled=False):
            per_bin = residual.float().sum(dim=1).reshape(-1)
            plane = acquired.to(device=residual.device, dtype=torch.float32)
            plane = plane.expand(batch, 1, height, width).reshape(-1)
            ring = self._rings(height, width, residual.device)
            # A scatter, not a GEMM: 0 * inf is NaN, so a matmul would spread one bad bin to
            # every cell; index_add keeps it inside its own.
            cell = (rung.to(residual.device)[:, None] * _RINGS + ring[None, :]).reshape(-1)
            cell_sum = per_bin.new_zeros(cells).index_add(0, cell, per_bin)
            cell_count = plane.new_zeros(cells).index_add(0, cell, plane)
        cell_sum = cell_sum.view(self.num_rungs, _RINGS)
        cell_count = cell_count.view(self.num_rungs, _RINGS)
        present = cell_count > 0
        error = cell_sum / cell_count.clamp_min(1.0)
        norm = torch.where(self.count > 0, self.v, error.detach()).clamp_min(_TINY)
        ratio = torch.where(present, error / norm, torch.zeros_like(error))
        loss = ratio.sum() / present.sum().clamp_min(1)
        if self.training and torch.is_grad_enabled():
            self._update(cell_sum.detach(), cell_count)
        return loss

    @torch.no_grad()
    def _update(self, cell_sum: Tensor, cell_count: Tensor) -> None:
        """EMA step over the cells the (all-reduced) batch populates; others stay untouched."""
        stats = torch.stack([cell_sum, cell_count])
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            # The loss sits outside the engine, so every rank holds a replica of the buffers.
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        mean = stats[0] / stats[1].clamp_min(1.0)
        # A non-finite cell keeps its old normaliser (the loss value already carries the NaN).
        seen = (stats[1] > 0) & torch.isfinite(mean)
        blended = self.ema_decay * self.v + (1.0 - self.ema_decay) * mean
        stepped = torch.where(self.count > 0, blended, mean)
        self.v.copy_(torch.where(seen, stepped, self.v))
        self.count.add_(seen.to(self.count.dtype))

    def _rings(self, height: int, width: int, device: torch.device) -> Tensor:
        """``ring_partition`` for this plane, built once per shape and device."""
        key = (height, width, device)
        if key not in self._ring_cache:
            self._ring_cache[key] = ring_partition(height, width, device)
        return self._ring_cache[key]

    def loss_state_dict(self) -> dict[str, Tensor]:
        """The normaliser, for the strategy checkpoint (a module with no parameter is not saved)."""
        return {"v": self.v.detach().clone(), "count": self.count.detach().clone()}

    def load_loss_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Restore :meth:`loss_state_dict`; a missing key or another ladder length raises."""
        missing = sorted({"v", "count"} - set(state))
        if missing:
            raise RuntimeError(f"ring_rung_normalized_l1 state lacks {missing}.")
        for key in ("v", "count"):
            buffer = getattr(self, key)
            if tuple(state[key].shape) != tuple(buffer.shape):
                raise RuntimeError(
                    f"ring_rung_normalized_l1 state {key} has shape {tuple(state[key].shape)}, "
                    f"the live loss {tuple(buffer.shape)}: another num_rungs."
                )
            buffer.copy_(state[key].to(buffer.device, buffer.dtype))
