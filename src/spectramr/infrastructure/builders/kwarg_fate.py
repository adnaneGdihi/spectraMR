"""One ``model.model_kwargs`` key's verdict (:class:`Fate`) and the constructor's own refusals.

``model_kwargs`` is a constructor-only namespace: a key the judge accepts is DELIVERED, a key
another owner claims or the constructor refuses is REFUSED (Article 8.3).
:func:`settings_kwarg_refusals` asks the constructed class which resolved keys it refuses.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["Fate", "FateKind", "settings_kwarg_refusals"]


class FateKind(enum.StrEnum):
    """What happened to one declared key."""

    DELIVERED = "delivered"
    REFUSED = "refused"


@dataclass(frozen=True)
class Fate:
    """One key's fate. ``target`` is the claiming owner (REFUSED) or the parameter it lands on.

    REFUSED: the constructor raises on it (``reason``, no ``target``), or the owner ``target``
    claims it and the build refuses the copy.
    """

    kind: FateKind
    target: str | None = None
    reason: str = ""

    def __str__(self) -> str:
        arrow = f"->{self.target}" if self.target else ""
        return f"{self.kind.value}{arrow}"


def _hook_refusals(contract_cls: type | None, resolved: Mapping[str, Any], settings: Any) -> list:
    hook = getattr(contract_cls, "model_kwarg_refusals", None)
    if not callable(hook):
        return []
    return list(hook(resolved, out_channels=getattr(settings.model, "out_channels", None)))


def settings_kwarg_refusals(settings: Any, *, model_cls: type | None = None) -> list:
    """Why the constructor refuses this arm, as ``KwargRefusal`` records; empty when it builds.

    Only a class declaring ``model_kwarg_refusals`` is judged. A refusal from
    ``resolve_generator_kwargs`` itself is one keyless record: the build raises on it too.
    """
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs

    contract_cls = model_cls
    if contract_cls is None:
        try:
            from spectramr.models.registry import get_model_class

            contract_cls = get_model_class(settings.model.model_type)
        except Exception:  # an unresolvable model is reported by the registry checks
            return []
    if not callable(getattr(contract_cls, "model_kwarg_refusals", None)):
        return []
    from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.branch_knobs import (
        KwargRefusal,
    )

    try:
        resolved = resolve_generator_kwargs(settings, model_cls=contract_cls)
    except (ValueError, ConfigurationError) as exc:
        return [KwargRefusal((), f"{type(exc).__name__}: {exc}")]
    return _hook_refusals(contract_cls, resolved, settings)
