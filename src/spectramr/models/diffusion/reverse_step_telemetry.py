"""Per-step, per-ring telemetry of a bounded reverse loop (P1.7 spec 2b).

:func:`~spectramr.models.diffusion.reverse_hooks.bound_estimate` bounds every
model estimate twice: the decay-envelope bin divisor, then the clamp to
``write_ceil``. Before this module both reported one maximum over the whole
trajectory, so a reader could not tell which step, or which part of k-space,
the bound acted on. :class:`StepRecorder` keeps, for every schedule step that
ran and every ring of :data:`~spectramr.core.metrics.ring_power.RING_PARTITION`:

* ``env``: the share of the unmeasured decay-bin coefficients whose bin divisor
  exceeds 1 (the envelope lowered them);
* ``clip``: the share of the bounded coefficients the clamp lowered;
* ``regret`` and ``frozen`` (``replace_freeze_dc_t0`` only): ``sum |x0_T - x_frozen|^2``
  over the unobserved bins the reveal plan froze at that step, and their count.
  ``x0_T`` is the terminal estimate that overwrites them. Model linear units:
  decompressed when the sampler is log-scaled, not multiplied by
  ``kspace_scale``; at ``sampler_sigma > 0`` it includes the reverse-step noise.

Rows are keyed by the step's index in ``last_schedule``, so ``sNN`` names the same
timestep in every batch and chunk; a step a hard-DC loop skips has no row.
Everything stays on device as numerator/denominator sums until
:meth:`StepRecorder.publish`, the one host sync, run once per ``sample()`` call
when the reverse record is built.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition
from spectramr.data.normalization.kspace_log import decompress_kspace_log

if TYPE_CHECKING:
    from torch import Tensor

#: Rows of one step's ``[len(ROWS), len(RING_PARTITION)]`` block.
ROWS: tuple[str, ...] = (
    "env_bound",
    "env_total",
    "clip_bound",
    "clip_total",
    "regret",
    "frozen",
)
_ENV, _CLIP, _REGRET, _FROZEN = 0, 2, 4, 5


class StepRecorder:
    """Device-side sums for one :meth:`PhysicsInformedColdDiffusion.sample` call."""

    def __init__(self, height: int, width: int, device: torch.device, *, log_scaled: bool) -> None:
        self._ring = ring_partition(height, width, device)
        self._shape = (height, width)
        self._log_scaled = log_scaled
        self._rows: dict[int, Tensor] = {}
        self._regret = False

    def _row(self, step: int) -> Tensor:
        if step not in self._rows:
            self._rows[step] = self._ring.new_zeros(
                len(ROWS), len(RING_PARTITION), dtype=torch.float32
            )
        return self._rows[step]

    def _by_ring(self, planes: Tensor) -> Tensor:
        """``[K, B, C, H, W]`` -> ``[K, rings]``: summed over batch, channels and each ring."""
        flat = planes.flatten(1, -3).sum(dim=1).flatten(1)
        out = flat.new_zeros(flat.shape[0], len(RING_PARTITION))
        return out.index_add_(1, self._ring, flat)

    def envelope(self, divisor_map: Tensor, target: Tensor, *, step: int) -> None:
        """The envelope bound: ``divisor_map`` broadcasts to ``target`` (``[B, 1, H, W]`` bool)."""
        bound = (divisor_map > 1).expand_as(target) & target
        self._row(step)[_ENV : _ENV + 2] += self._by_ring(torch.stack([bound, target]).float())

    def clamp(self, binds: Tensor, bounded: Tensor, *, step: int) -> None:
        """The clamp, from :func:`~spectramr.models.diffusion.kspace_process.ceiling_bind_mask`."""
        self._row(step)[_CLIP : _CLIP + 2] += self._by_ring(torch.stack([binds, bounded]).float())

    def _linear(self, x: Tensor) -> Tensor:
        return decompress_kspace_log(x, channel_dim=-3) if self._log_scaled else x

    def regret(
        self,
        x0_terminal: Tensor,
        x_frozen: Tensor,
        first: Tensor,
        unobserved: Tensor,
        *,
        step: int,
    ) -> None:
        """``sum |x0_T - x_frozen|^2`` and the bin count per (freezing step, ring).

        ``first`` is ``RevealPlan.first``: the schedule step that writes each bin, -1
        for none. Bins the terminal ``step`` writes itself were never frozen and are
        excluded, so a restorer that never changes its estimate scores 0.
        """
        from spectramr.models.diffusion.kspace_process import paired_squared_magnitude

        diff = self._linear(x0_terminal) - self._linear(x_frozen)
        power = paired_squared_magnitude(diff).sum(dim=-3)
        writer = first.amax(dim=-3).long()
        keep = (writer >= 0) & (unobserved.amin(dim=-3) > 0)
        keep = keep.to(power.dtype)
        rings = len(RING_PARTITION)
        index = (writer.clamp(0, step) * rings + self._ring.view(self._shape)).flatten()
        sums = power.new_zeros(2, (step + 1) * rings)
        sums.index_add_(1, index, torch.stack([(power * keep).flatten(), keep.flatten()]))
        sums = sums.view(2, step + 1, rings)
        # Row ``step`` holds what the terminal call wrote itself: never frozen, never copied.
        for s, row in self._rows.items():
            if s < step:
                row[_REGRET : _FROZEN + 1] = sums[:, s]
        self._regret = True

    def publish(self) -> dict[str, Any] | None:
        """The host record ``{"table": {step: [row][ring]}, "regret": bool}``; the one sync."""
        if not self._rows:
            return None
        steps = sorted(self._rows)
        table = torch.stack([self._rows[s] for s in steps]).tolist()
        return {"table": dict(zip(steps, table, strict=True)), "regret": self._regret}


def merge_step_records(
    held: dict[str, Any] | None, new: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Sum two chunks' records by schedule step; a step one chunk skipped adds nothing."""
    if held is None or new is None:
        return new if held is None else held
    table = {s: [list(r) for r in rows] for s, rows in held["table"].items()}
    for s, rows in new["table"].items():
        if s in table:
            pairs = zip(table[s], rows, strict=True)
            table[s] = [[p + q for p, q in zip(a, b, strict=True)] for a, b in pairs]
        else:
            table[s] = [list(r) for r in rows]
    return {"table": dict(sorted(table.items())), "regret": held["regret"] and new["regret"]}


def envelope_bind_fraction(record: dict[str, Any]) -> float | None:
    """Largest per-step share of envelope-bounded coefficients; None when no step had an envelope."""
    shares = [
        sum(rows[_ENV]) / sum(rows[_ENV + 1])
        for rows in record["table"].values()
        if sum(rows[_ENV + 1]) > 0
    ]
    return max(shares) if shares else None


def step_columns(record: dict[str, Any]) -> dict[str, float]:
    """``val_rev_s{i:02d}_{env|clip}_bind_{ring}``, ``..._frozen_{ring}``, ``..._regret_{ring}``.

    ``i`` is the schedule index. A ring with no coefficient of the kind at that step
    is omitted rather than 0; frozen and regret need at least one frozen bin.
    """
    out: dict[str, float] = {}
    for i, rows in record["table"].items():
        for r, ring in enumerate(RING_PARTITION):
            for name, row in (("env", _ENV), ("clip", _CLIP)):
                if rows[row + 1][r] > 0:
                    out[f"val_rev_s{i:02d}_{name}_bind_{ring}"] = rows[row][r] / rows[row + 1][r]
            if record["regret"] and rows[_FROZEN][r] > 0:
                out[f"val_rev_s{i:02d}_frozen_{ring}"] = rows[_FROZEN][r]
                out[f"val_rev_s{i:02d}_regret_{ring}"] = rows[_REGRET][r]
    return out


__all__ = [
    "ROWS",
    "StepRecorder",
    "envelope_bind_fraction",
    "merge_step_records",
    "step_columns",
]
