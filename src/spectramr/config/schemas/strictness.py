"""Shared strictness bases — the single source of truth for the schema policy.

Historically every one of the ~230 config-schema classes hand-declared its own
``model_config``. The policy drifted (15 non-frozen blocks, one with no
``model_config`` at all, one ``model_*`` block missing ``protected_namespaces``)
and ``schemas/__init__.py`` documented an invariant that was not actually true.

These three bases make the policy declarable in one line and impossible to get
subtly wrong. New schemas SHOULD inherit one of them; the package-wide invariant
(frozen everywhere, ``extra='allow'`` only where reviewed,
``protected_namespaces=()`` wherever a ``model_*`` field exists) is enforced for
*all* classes — inherited or inline — by
``tests/unit/config/test_schema_strictness_policy.py``.

Tier guide
----------
``StrictSchema``
    ``extra='forbid'`` — the **default**. An unknown key is a load-time
    ``ValidationError`` rather than a silently-dropped facade knob (CLAUDE.md
    pitfall #9 / #16). Use this unless you have a concrete reason not to.

``NamedKeySchema``
    ``StrictSchema`` with a message that also gives the closest known key; the
    ``losses`` blocks use it, where the names are many and alike.

``DeadKeySchema``
    ``NamedKeySchema`` for a block whose old YAMLs still set keys that nothing
    reads. The class lists them in ``DEAD_KEYS``: those load and are dropped (the
    execution ledger and ``spectramr audit`` report them), any other unknown key is
    refused. Remove a key from the list once no YAML sets it; never add one for a
    new setting.

``StrategySchema``
    ``extra='allow'`` — reserved for the strategy / adapter / audit blocks that
    *forward* strategy-specific knobs read downstream via ``getattr`` / ``hasattr``.
    This is the facade hole of pitfall #16: an unread/typo'd strategy knob is
    accepted silently. Closing it (a per-``strategy_class`` typed-knob audit) is
    tracked in ``docs/superpowers/specs/2026-06-12-schema-strictness-and-strategy-knob-audit.rst``.
    Every ``extra='allow'`` class is enumerated in the test's ``ALLOW_ALLOWLIST``
    so a new one cannot appear without a conscious review.

All three are ``frozen=True`` (non-negotiable #1 / #4 — config is immutable after
load) and disable the protected ``model_`` namespace (MRI configs legitimately
use ``model_type`` / ``model_kwargs`` / ``model_domain`` field names).
"""

from __future__ import annotations

import difflib
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_validator


class StrictSchema(BaseModel):
    """Frozen, ``extra='forbid'`` — the default config-schema base."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class NamedKeySchema(BaseModel):
    """:class:`StrictSchema` whose refusal names each unknown key and the closest known one."""

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    DEAD_KEYS: ClassVar[frozenset[str]] = frozenset()

    # Runs after the validators of a subclass, so a retired key keeps its own message.
    @model_validator(mode="before")
    @classmethod
    def _refuse_unknown_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        known = set(cls.model_fields)
        parts = []
        for key in sorted(str(k) for k in data if k not in known | cls.DEAD_KEYS):
            near = difflib.get_close_matches(key, known, n=1)
            parts.append(f"{key!r}" + (f" (did you mean {near[0]!r}?)" if near else ""))
        if parts:
            raise ValueError(
                f"{cls.__name__} has no setting {', '.join(parts)}; it would have no effect. "
                f"Known settings: {', '.join(sorted(known))}."
            )
        return data


class DeadKeySchema(NamedKeySchema):
    """:class:`NamedKeySchema` that drops the keys of ``DEAD_KEYS`` (see module docstring)."""

    model_config = ConfigDict(extra="ignore", frozen=True, protected_namespaces=())


class StrategySchema(BaseModel):
    """Frozen, ``extra='allow'`` — strategy/adapter knob-forwarding blocks only."""

    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())


__all__ = ["DeadKeySchema", "NamedKeySchema", "StrategySchema", "StrictSchema"]
