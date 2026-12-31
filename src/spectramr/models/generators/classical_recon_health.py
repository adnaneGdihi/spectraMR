"""What the solves of one validation pass reported: items per status, and per quality check the
items past its limit and the worst value.

Counts stay on the solve's device until :meth:`SolveTally.report` reads them all at once.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch

from spectramr.models.generators.classical_recon_noncartesian import off_grid
from spectramr.models.generators.classical_recon_volumes import (
    mask_is_region,
    scored_map_record,
)

try:
    from spectramr_io.solvers import STATUS
except ImportError:
    STATUS = ()

__all__ = ["SolveTally", "solver_record"]

logger = logging.getLogger(__name__)

#: Statuses that turn the pass's line into a warning.
_FAILED = ("breakdown", "nonfinite", "diverged")


def solver_record(model: Any, version: str) -> dict[str, Any]:
    """What ``model`` solves with the library at ``version``, for provenance."""
    drift = {} if model.drift_order is None else {"drift_order": model.drift_order}
    if model.items is not None:
        return {
            **drift,
            "solver": model.method,
            "library": f"spectramr_io {version}",
            "parameters": model.resolved,
            "data_scale": "the unit each item's record states",
            "solver_items": model.items,
        }
    basis, scale = model.basis, model.phase_scale
    weighted = "magnitude" in model.array_names
    weights = "the manifest's magnitude, squared" if weighted else "the mask alone"
    if off_grid(model.meta):
        weights = "the loader's density weights" if model.density_weights else "none"
    return {
        "solver": model.method,
        "library": f"spectramr_io {version}",
        "parameters": model.resolved,
        "data_scale": "the loader's field data, not k-space (ppm for a volume method)"
        if mask_is_region(model.meta)
        else "the arm's normalised linear k-space",
        **({} if basis is None else {"temporal_basis": basis.record}),
        **({"nonnegative_signal": True} if model.nonnegative_signal else {}),
        **({} if model.input_holds == "magnitude" else {"input_holds": model.input_holds}),
        **drift,
        **({} if scale is None else {"phase_rad_per_ppm": scale}),
        **({"data_weights": weights} if "weights" in model.meta.get("optional", ()) else {}),
        **scored_map_record(model.meta),
    }


class SolveTally:
    """Device-side sums over the ``SolveResult`` of every solve since the last report."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        """Drop every sum."""
        self._statuses: torch.Tensor | None = None
        #: name -> [items past the limit, worst signed value (larger is worse), side, limit].
        self._quality: dict[str, list[Any]] = {}

    def add(self, result: Any) -> None:
        """Count one solve, with no host read."""
        status = result.info["status"].flatten()
        codes = torch.arange(len(STATUS), device=status.device)
        counts = (status[:, None] == codes).sum(0)
        self._statuses = counts if self._statuses is None else self._statuses + counts
        for name, entry in result.info["quality"].items():
            side, limit = entry["limit"]
            sign = 1.0 if side == "<=" else -1.0
            measured = entry["value"]
            if (per_item := result.info.get(name)) is not None:
                # NaN where the solve measured nothing: the value from the mask then holds.
                values = per_item.flatten()
                if measured is not None:
                    values = torch.where(values.isnan(), float(measured), values)
                over = (sign * values > sign * limit).sum()
                worst = torch.nan_to_num(sign * values, nan=-math.inf, posinf=math.inf).max()
            elif measured is not None:
                # Measured from the mask once per solve: it speaks for every item of that solve.
                over = status.new_full((), 0 if entry["ok"] else status.numel())
                worst = status.new_full((), sign * float(measured), dtype=torch.float64)
            else:
                continue
            held = self._quality.get(name)
            if held is None:
                self._quality[name] = [over, worst.double(), side, limit]
                continue
            held[0] = held[0] + over
            held[1] = torch.fmax(held[1], worst.double())

    def report(self) -> dict[str, float]:
        """The pass's record, read in one transfer, logged once, and the sums cleared."""
        if self._statuses is None:
            return {}
        names = list(self._quality)
        flat = [self._statuses.double()]
        for name in names:
            flat.append(torch.stack([v.double() for v in self._quality[name][:2]]))
        values = torch.cat(flat).tolist()
        record = {f"val_solver_status_{s}": values[i] for i, s in enumerate(STATUS)}
        counts = {s: int(values[i]) for i, s in enumerate(STATUS) if values[i]}
        checks = []
        failed = sum(counts.get(s, 0) for s in _FAILED)
        record["val_solver_failed_items"] = float(failed)
        bad = failed > 0
        if bad:
            checks.append(
                f"{failed} items FAILED: a finite image counts in this pass's scores, a "
                "non-finite one is left out of their means"
            )
        for j, name in enumerate(names):
            over, worst = values[len(STATUS) + 2 * j : len(STATUS) + 2 * j + 2]
            side, limit = self._quality[name][2:]
            if worst == -math.inf:
                continue  # no item had a value: a zero count would read as passed
            record[f"val_solver_quality_{name}_items_past_limit"] = over
            worst = (worst if side == "<=" else -worst) + 0.0  # no -0.0
            record[f"val_solver_quality_{name}_worst"] = worst
            checks.append(
                f"{name} {side} {limit}: {int(over)} items in solves past it, worst {worst:.4g}"
            )
            bad = bad or over > 0
        self.clear()
        logger.log(
            logging.WARNING if bad else logging.INFO,
            "[classical_recon] solves of this validation pass: items by status %s%s",
            counts,
            "".join(f"; {c}" for c in checks),
        )
        return record
