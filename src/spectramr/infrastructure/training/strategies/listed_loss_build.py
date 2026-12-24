"""Build a strategy's registered loss terms with the ``kwargs:`` of their loss-list entries."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from torch import nn

from spectramr.models.losses.entry_kwargs import resolve_entry_kwargs
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import listed_entry_kwargs


def build_listed_losses(
    losses: Any,
    names: Iterable[str],
    device: Any,
    fixed: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, nn.Module]:
    """``name -> loss`` built from the entry kwargs in ``losses`` merged with ``fixed[name]``.

    With no entry for ``name`` the call is ``create_loss(name, **fixed[name])``.
    """
    fixed = fixed or {}
    return {
        name: create_loss(
            name, **resolve_entry_kwargs(name, listed_entry_kwargs(losses, name), fixed.get(name))
        ).to(device)
        for name in names
    }
