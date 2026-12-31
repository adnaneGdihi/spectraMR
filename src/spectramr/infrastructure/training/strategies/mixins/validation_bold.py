"""The simulated truth of a BOLD run, from the validation batch to the metrics that grade activation."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.metrics.bold_activation import BOLD_FIELDS
from spectramr.core.metrics.registry import MetricsRegistry
from spectramr.data.batch_fields import batch_tensor

__all__ = ["bold_fields"]


def bold_fields(names: tuple[str, ...], batch_data: Any, like: torch.Tensor) -> dict[str, Any]:
    """The ``bold_*`` fields ``names`` need, laid out as ``like`` ``[B, T, H, W]``: the slices of a
    run are rows of it. Empty when no metric needs them."""
    from .validation_context import fold_depth

    wanted = [n for n in names if set(BOLD_FIELDS) & set(MetricsRegistry.needs(n))]
    if not wanted:
        return {}
    found = {field: batch_tensor(batch_data, key) for field, key in BOLD_FIELDS.items()}
    if missing := sorted(BOLD_FIELDS[f] for f, v in found.items() if v is None):
        raise ValueError(
            f"{wanted} grade the activation of a simulated BOLD run, and the validation batch has no "
            f"{missing}: use data.dataset_type: scanner_twin with item: series."
        )
    out = {k: v.to(like.device, non_blocking=True) for k, v in found.items() if v is not None}
    design, slices = out["bold_design"], 1
    if design.ndim == 4:  # [B, T, slices, K]
        slices = design.shape[2]
        out["bold_design"] = design.transpose(1, 2).flatten(0, 1)
    for field in ("bold_amplitude", "bold_activation"):
        out[field] = fold_depth(out[field])[0]
    out["bold_te_s"] = out["bold_te_s"].reshape(-1).repeat_interleave(slices)
    return out
