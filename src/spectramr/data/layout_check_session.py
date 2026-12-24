"""The per-split session of the batch-layout check: bind loaders, observe once, record."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.data.layout import ROUTE_LAYOUTS
from spectramr.data.layout_check import (
    MISMATCH,
    PASS,
    STRICT_INVARIANTS,
    BatchLayoutMismatchError,
    CollationPlan,
    check_batch_layout,
    input_of,
    leaf,
    shape_of,
)

logger = logging.getLogger(__name__)

__all__ = ["BatchLayoutCheck", "plan_from_loader", "strict_refusal"]


def plan_from_loader(loader: Any, loader_patch_depth: int | None = None) -> CollationPlan | None:
    """The plan of the collate function ``loader`` runs; ``None`` when it is not one of ours."""
    owner = getattr(getattr(loader, "collate_fn", None), "__self__", None)
    handling = getattr(owner, "depth_handling", None)
    if handling is None:
        return None
    unset = {"squeeze_depth": False, "flatten_3d_to_2d": False, "slab": False}
    return CollationPlan(**unset | handling(), loader_patch_depth=loader_patch_depth)


class BatchLayoutCheck:
    """One route's check; ``observe`` the first batch of a split, ``record`` it for provenance."""

    def __init__(self, route: str, waived: Mapping[str, str] | None = None) -> None:
        self.route = route
        self.waived = dict(waived or {})
        self._plans: dict[str, CollationPlan | None] = {}
        self._records: dict[str, dict[str, Any]] = {}

    def bind_loaders(self, loaders: Mapping[str, Any], loader_patch_depth: int | None) -> None:
        """Read each split's applied collation from the loader that will serve it."""
        for split, loader in loaders.items():
            self._plans[split] = plan_from_loader(loader, loader_patch_depth)

    def observe(self, split: str, batch: Any, *, wrappers: tuple[str, ...] = ()) -> None:
        """Check the first ``batch`` of ``split``; later calls are ignored.

        A checker failure is recorded, not raised. Raises ``BatchLayoutMismatchError`` only for
        an unwaived mismatch of an invariant in ``STRICT_INVARIANTS``, which is empty today.
        """
        if split in self._records:
            return
        plan = self._plans.get(split)
        layout = ROUTE_LAYOUTS.get(self.route)
        record: dict[str, Any] = {
            "route": self.route,
            "status": "ok",
            "declared": layout.stamp() if layout is not None else "undeclared",
            "applied": None
            if plan is None
            else {
                "squeeze_depth": plan.squeeze_depth,
                "flatten_3d_to_2d": plan.flatten_3d_to_2d,
                "slab": plan.slab,
                "loader_patch_depth": plan.loader_patch_depth,
                "wrappers": list(wrappers),
            },
            "waived": dict(self.waived),
        }
        self._records[split] = record
        report = None
        try:
            report = check_batch_layout(
                layout, batch, plan=plan, wrappers=wrappers, waived=self.waived
            )
            inp = input_of(batch)
            record["observed"] = {
                "keys": sorted(str(k) for k in batch) if isinstance(batch, Mapping) else None,
                "input": {
                    "shape": list(shape_of(inp) or ()),
                    "dtype": str(getattr(leaf(inp), "dtype", None)),
                },
            }
            record.update(report.as_record())
            logger.info(
                "[layout] %s batch on route %r: %d mismatch(es) %s",
                split,
                self.route,
                report.mismatch_count,
                {k: v["verdict"] for k, v in report.checks.items() if v["verdict"] != PASS},
            )
        except Exception as exc:
            record.update(status="checker_error", error=f"{type(exc).__name__}: {exc}")
            record.setdefault("checks", {})
            record.setdefault("mismatch_count", 0)
            logger.warning("[layout] check of the %s batch failed: %s", split, exc)
        if report is not None:
            bad = [
                k
                for k, v in report.checks.items()
                if k in STRICT_INVARIANTS and v["verdict"] == MISMATCH
            ]
            if bad:
                raise BatchLayoutMismatchError(f"{split} batch breaks {bad}: {report.checks}")

    def record(self, split: str) -> dict[str, Any] | None:
        return self._records.get(split)


def strict_refusal(trace: Mapping[str, Any]) -> str | None:
    """Why ``verify_run`` must refuse ``trace``: an unwaived mismatch of a strict invariant."""
    for phase in ("train", "validation"):
        block = trace.get(phase)
        checks = (
            (block.get("batch_layout") or {}).get("checks") if isinstance(block, Mapping) else None
        )
        for name, check in (checks or {}).items():
            if name in STRICT_INVARIANTS and check.get("verdict") == MISMATCH:
                return f"{phase} batch layout breaks {name}: {check.get('detail')}"
    return None
