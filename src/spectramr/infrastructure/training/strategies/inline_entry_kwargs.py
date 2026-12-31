"""Refuse list-entry ``kwargs:`` for a loss the resolved strategy computes inline and ignores them for."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.loss_folding import inline_losses_for
from spectramr.models.losses.weights import canonical_loss_name


def declared_routed_loss_kwargs(cls: type) -> frozenset[str]:
    """The loss names ``cls`` builds through ``build_listed_losses``/``resolve_entry_kwargs``."""
    for klass in cls.__mro__:
        declared = klass.__dict__.get("routed_loss_kwargs")
        if declared is not None:
            return frozenset(canonical_loss_name(n) for n in declared)
    return frozenset()


def reject_kwargs_ignored_by_inline_strategy(
    strategy_cls: type, name: str, kwargs: Mapping[str, Any], settings: Any = None
) -> None:
    """Raise when ``kwargs`` of entry ``name`` would be dropped by ``strategy_cls``'s inline term."""
    if not kwargs:
        return
    canonical = canonical_loss_name(name)
    if canonical not in (inline_losses_for(strategy_cls, settings) or frozenset()):
        return
    if canonical in declared_routed_loss_kwargs(strategy_cls):
        return
    raise ConfigurationError(
        f"{strategy_cls.__name__} computes loss {name!r} inline and ignores entry kwargs: "
        f"{sorted(kwargs)} would not reach the objective. Remove them from the list entry, or "
        "route the term through build_listed_losses and declare it in routed_loss_kwargs."
    )
