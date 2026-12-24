"""Per-layer gradient share and update-to-weight ratio, every ``logging.intervals.histogram`` steps.

Two quantities that hold on every optimizer path, whatever the loss scaling or clipping:

- ``grad_share`` = ||g_l|| / ||g||: a loss scale (AMP) or a global-norm clip multiplies every
  layer's gradient by the same factor, which cancels. The absolute total is already logged
  before clipping as ``grad_norm/pre_clip``.
- ``update_ratio`` = ||w_after - w_before|| / ||w_before||: the update the optimizer actually
  applied, read from the weights themselves. The weights are copied on device just before a
  sampled step and released right after it.

Norms are computed with ``torch._foreach_norm`` and moved to the host once per sampled step
(non-negotiable 9). Only the main rank records; under a sharded wrapper the norms are of that
rank's shard, which the ``world_size`` column says.
"""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from typing import Any

import torch

from spectramr.core.module_utils import local_shard
from spectramr.core.seeding import seed_stamp

logger = logging.getLogger(__name__)

CSV_NAME = "gradient_norms.csv"
FIELDS = ("iteration", "layer", "grad_share", "update_ratio", "weight_norm", "world_size")


def _world_size() -> int:
    dist = torch.distributed
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


class GradientNorms:
    """Brackets one training step: :meth:`before_step` copies, :meth:`after_step` measures."""

    def __init__(self, run_dir: str | Path, interval: int) -> None:
        self.path = Path(run_dir) / "analysis" / "gradient_logs" / CSV_NAME
        self.interval = int(interval)
        self._before: list[torch.Tensor] | None = None
        self._names: list[str] = []
        self._reported_absent = False

    def _params(self, model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
        trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        held = [(n, p) for n, p in trained if local_shard(p).numel()]
        if len(held) < len(trained) and not self._reported_absent:
            self._reported_absent = True
            logger.warning(
                "gradient norms: %d of %d parameters are not held on this rank and have no row",
                len(trained) - len(held),
                len(trained),
            )
        return held

    def before_step(self, iteration: int, model: torch.nn.Module | None) -> None:
        if model is None or iteration % self.interval != 0:
            return
        named = self._params(model)
        if not named:
            return
        self._names = [n for n, _ in named]
        with torch.no_grad():
            self._before = [local_shard(p).clone() for _, p in named]

    def after_step(
        self, iteration: int, model: torch.nn.Module | None, tb_writer: Any = None
    ) -> dict[str, float] | None:
        """Write one row per layer; None when this step was not sampled or did not update."""
        before, self._before = self._before, None
        if before is None or model is None:
            return None
        named = self._params(model)
        if [n for n, _ in named] != self._names:
            logger.warning("gradient norms: the parameter set changed during a step; skipped")
            return None
        params = [local_shard(p) for _, p in named]
        with torch.no_grad():
            weight = torch._foreach_norm(before)
            delta = torch._foreach_norm(torch._foreach_sub(params, before))
            grads = [
                local_shard(p.grad if p.grad is not None else torch.zeros_like(p)) for _, p in named
            ]
            gnorm = torch._foreach_norm(grads)
            dev = params[0].device
            table = torch.stack(
                [torch.stack([t.to(dev).float() for t in col]) for col in (gnorm, delta, weight)]
            ).cpu()  # the one host transfer of this step
        g, d, w = (table[i].tolist() for i in range(3))
        if not any(d):  # an accumulation step: the optimizer did not move
            return None
        total = math.sqrt(sum(x * x for x in g)) or float("nan")
        rows = [
            (iteration, name, gi / total, di / wi if wi else float("nan"), wi, _world_size())
            for name, gi, di, wi in zip(self._names, g, d, w, strict=True)
        ]
        self._write(rows)
        ratios = [r[3] for r in rows if math.isfinite(r[3])]
        top = max(rows, key=lambda r: r[2] if math.isfinite(r[2]) else -1.0)
        summary = {
            "update_ratio_max": max(ratios) if ratios else float("nan"),
            "update_ratio_median": sorted(ratios)[len(ratios) // 2] if ratios else float("nan"),
            "grad_share_max": top[2],
        }
        if tb_writer is not None:
            tb_writer.scalars(summary, iteration, "train/gradients")
            tb_writer.scalars(
                {f"{r[1].replace('.', '/')}": r[3] for r in rows}, iteration, "train/update_ratio"
            )
            tb_writer.scalars(
                {f"{r[1].replace('.', '/')}": r[2] for r in rows}, iteration, "train/grad_share"
            )
        return summary

    def _write(self, rows: list[tuple]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        stamp = seed_stamp()
        with self.path.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow((*FIELDS, *stamp))
            w.writerows((*r, *stamp.values()) for r in rows)
