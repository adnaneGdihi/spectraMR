"""Which answers a loss needs that a batch may be marked as lacking (``available``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["absent_answers"]


def absent_answers(loss_fn: Any, available: Mapping[str, bool] | None) -> list[str]:
    """The ``needs_answers`` of ``loss_fn`` that ``available`` marks absent.

    ``None`` is a batch without the marker: nothing is known to be absent, so the loss runs and
    raises itself when its input is missing. A domain bridge is read through to its loss.
    """
    if available is None:
        return []
    inner = getattr(loss_fn, "spatial_loss_fn", None)
    needs = getattr(loss_fn if inner is None else inner, "needs_answers", ())
    if unknown := [name for name in needs if name not in available]:
        raise ValueError(f"the batch's 'available' marker does not say whether it has {unknown}")
    return [name for name in needs if not available[name]]
