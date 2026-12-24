"""The load-time judge of a swept ``model.<field>`` that ``model.model_kwargs`` contradicts.

``apply_model_field_sweep`` forwards top-level ``model.*`` fields but never overwrites a key the
kwargs already carry, so an explicit ``model.base_channels: 8`` next to
``model_kwargs.base_channels: 16`` silently built 16. ``judge_model_kwargs`` appends these
refusals, so audit, the probe and ``ModelBuilder.build_generator`` raise on it from one owner.
A field left at its default, or declared once, or declared twice with one value, is not judged.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.builders.generator_contract import SKIP_MODEL_FIELDS
from spectramr.infrastructure.builders.kwarg_fate import Fate, FateKind

__all__ = ["judge_model_field_contradictions"]

# in_channels/out_channels are popped by the sweep and judged by the fate's model_field step.
_JUDGED_ELSEWHERE = frozenset({"in_channels", "out_channels"})


def judge_model_field_contradictions(settings: Any) -> dict[str, Any]:
    """``{key: Judgement}`` for each explicit ``model.<key>`` whose value differs from ``model_kwargs[key]``."""
    from spectramr.infrastructure.builders.model_kwarg_relocations import Judgement, KwargClass

    model = settings.model
    declared = getattr(model, "model_kwargs", None) or {}
    explicit = getattr(model, "model_fields_set", None) or ()
    out: dict[str, Judgement] = {}
    for key in sorted(declared):
        if key not in explicit or key in SKIP_MODEL_FIELDS or key in _JUDGED_ELSEWHERE:
            continue
        field_value = getattr(model, key, None)
        if field_value is None or field_value == declared[key]:
            continue
        message = (
            f"model.{key}={field_value!r} contradicts model.model_kwargs.{key}={declared[key]!r}; "
            "both set one constructor argument. Declare it once."
        )
        fate = Fate(FateKind.REFUSED, f"model.{key}", message)
        out[key] = Judgement(KwargClass.REFUSED, fate, message, True)
    return out
