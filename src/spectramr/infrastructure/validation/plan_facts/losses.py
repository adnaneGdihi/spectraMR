"""The loss fact: every active declared loss, where it sits and how its list fares."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["LossFact", "loss_fact"]


@dataclass(frozen=True)
class LossFact:
    """Per active declared loss, in any of the four lists: where it sits and how it fares.

    Each entry is ``(list, raw, canonical, registered, folding)``. ``folding`` is the
    strategy's declaration for that list (``list_folding``): True folded, False
    dropped, None undeclared, in which case the entry is unverified, never passed.
    """

    entries: tuple[tuple[str, str, str, bool, bool | None], ...]
    inline: frozenset[str]
    sources: tuple[str, ...] = (
        "loss_ownership_checks.declared_list_entries",
        "losses.canonical_loss_name",
        "loss_folding.declared_inline_losses",
        "loss_folding.list_folding",
    )


def loss_fact(settings: Any, cls: type | None) -> LossFact:
    """The loss fact, read against the strategy class ``cls`` (``None``: none resolved)."""
    from spectramr.infrastructure.training.strategies.loss_folding import (
        LOSS_LISTS,
        declared_inline_losses,
        list_folding,
    )
    from spectramr.infrastructure.validation.witness.checks.loss_ownership_checks import (
        declared_list_entries,
    )
    from spectramr.models.losses.registry import LossRegistry
    from spectramr.models.losses.weights import canonical_loss_name

    available = set(LossRegistry.list_available())
    folding = list_folding(cls) if cls is not None else dict.fromkeys(LOSS_LISTS)
    entries = tuple(
        (lst, name, canonical_loss_name(name), name in available, folding[lst])
        for lst in LOSS_LISTS
        for name in declared_list_entries(settings, lst)
    )
    inline = (declared_inline_losses(cls) if cls is not None else None) or frozenset()
    return LossFact(entries=entries, inline=inline)
