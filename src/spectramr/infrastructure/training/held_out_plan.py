"""The held-out plan the validation seam runs, as recorded in provenance.

Split out of :mod:`spectramr.infrastructure.training.held_out_pass`.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.infrastructure.training.utils.held_out_severity import (
    HELD_OUT_KEY_TEMPLATES,
    declared_held_out_levels,
)

__all__ = ["held_out_eval_provenance"]


def held_out_eval_provenance(config: Any, strategy: Any) -> dict[str, Any] | None:
    """The held-out plan the validation seam runs; ``None`` when nothing is declared."""
    declared = declared_held_out_levels(type(strategy), config)
    if not declared:
        return None
    record: dict[str, Any] = {}
    for kind, (key, levels) in declared.items():
        entry: dict[str, Any] = {"key": key, "levels": [float(s) for s in levels]}
        if kind is HeldOutLevelKind.SEVERITY:
            axes = strategy.held_out_axes() if hasattr(strategy, "held_out_axes") else None
            entry["axes"] = None if axes is None else [str(a) for a in axes]
            entry["metric_key"] = HELD_OUT_KEY_TEMPLATES[HeldOutLevelKind.SEVERITY]
        elif kind is HeldOutLevelKind.ACCELERATION:
            entry["metric_key"] = HELD_OUT_KEY_TEMPLATES[HeldOutLevelKind.ACCELERATION]
        elif kind is HeldOutLevelKind.VALIDATION_TWIN:
            twin = getattr(strategy, "validation_twin", None)
            entry.update(twin.provenance() if twin is not None else {"layout": None})
            entry["metric_key"] = HELD_OUT_KEY_TEMPLATES[HeldOutLevelKind.VALIDATION_TWIN]
            entry["twin_draws"] = "fixed_per_batch"  # pinned to the batch index
        record[str(kind)] = entry
    record["split"] = "val"
    record["paired_draws"] = True  # each level replays the ID call's RNG (HeldOutPass.run)
    record["schema_version"] = 1
    return record
