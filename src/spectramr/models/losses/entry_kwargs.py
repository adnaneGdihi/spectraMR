"""One owner of how a loss-list entry's ``kwargs:`` reach the registered loss constructor."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.core.component_signature import signature_contract
from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.registry import LossRegistry


def reject_unroutable_kwargs(name: str, kwargs: Mapping[str, Any]) -> None:
    """Raise when a key in ``kwargs`` is not a parameter of ``name``'s constructor."""
    if not kwargs:
        return
    loss_cls = LossRegistry.get_loss_class(name)
    if loss_cls is None:
        return  # an unknown loss name is ``create``'s error to report
    contract = signature_contract(loss_cls)
    # A **kwargs ctor accepts everything, and a class with no owned __init__ declares no contract.
    if contract.accepts_var_kwargs or not contract.owner:
        return
    unroutable = sorted(k for k in kwargs if k not in contract.accepted)
    if unroutable:
        raise ConfigurationError(
            f"Loss {name!r} cannot consume {unroutable}. {contract.owner}.__init__ accepts "
            f"{sorted(contract.accepted)}. A kwarg that never reaches the constructor changes "
            "the objective silently."
        )


def resolve_entry_kwargs(
    name: str, declared: Mapping[str, Any], controlled: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """``declared`` entry kwargs merged with the arguments the caller itself controls.

    Raises when a declared key collides with a controlled one or is not a constructor parameter.
    """
    controlled = dict(controlled or {})
    clash = sorted(set(declared) & set(controlled))
    if clash:
        raise ConfigurationError(
            f"Loss {name!r}: kwargs {clash} are fixed by the strategy that builds this term "
            f"(controlled arguments: {sorted(controlled)}); remove them from the list entry."
        )
    reject_unroutable_kwargs(name, declared)
    return {**declared, **controlled}
