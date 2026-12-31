"""The losses a strategy trains on that its arm must declare."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.registry import LossRegistry, create_loss
from spectramr.models.losses.weights import (
    build_loss_weight_table,
    canonical_loss_name,
    listed_entry_kwargs,
)


def required_losses_for(cls: type, settings: Any) -> dict[str, str]:
    """``name -> loss list`` of what ``cls`` trains on under this config.

    The nearest ``required_losses`` along the MRO, plus ``config_required_losses(settings)``
    of a strategy whose objective depends on a knob.
    """
    declared: Mapping[str, str] = getattr(cls, "required_losses", None) or {}
    extra = getattr(cls, "config_required_losses", None)
    by_config = extra(settings) if extra is not None and settings is not None else {}
    return {canonical_loss_name(n): where for n, where in {**declared, **by_config}.items()}


def missing_required_losses(cls: type, settings: Any) -> dict[str, str]:
    """The required losses this arm declares nowhere; a declared weight of 0 is a declaration."""
    table = build_loss_weight_table(getattr(settings, "losses", None))
    required = required_losses_for(cls, settings)
    return {name: where for name, where in required.items() if name not in table}


def describe_missing(cls: type, missing: Mapping[str, str]) -> str:
    """What the arm must add, as YAML."""
    entries = "; ".join(
        f"losses.{where}: - {{name: {name}, weight: <w>}}" for name, where in missing.items()
    )
    return (
        f"{cls.__name__} trains on {sorted(missing)}, which this arm does not declare. Its "
        f"objective comes from the configuration, so add {entries} (weight 0 turns a term off)."
    )


def refuse_missing_required_losses(cls: type, settings: Any) -> None:
    """Raise unless the arm declares every required loss, with arguments that reach it."""
    from .inline_entry_kwargs import reject_kwargs_ignored_by_inline_strategy

    if missing := missing_required_losses(cls, settings):
        raise ConfigurationError(describe_missing(cls, missing))
    for name in required_losses_for(cls, settings):
        kwargs = listed_entry_kwargs(settings.losses, name)
        reject_kwargs_ignored_by_inline_strategy(cls, name, kwargs or {}, settings)
        if kwargs and LossRegistry.is_strategy_only(name):
            try:
                create_loss(name, **kwargs)
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ConfigurationError(f"losses entry {name!r}: {exc}") from exc
