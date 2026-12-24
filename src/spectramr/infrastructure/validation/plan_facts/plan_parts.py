"""The registry of ``PLAN.bend`` parts: one declared intent, the one model it imports, its renderer.

A part turns an arm's facts into a closed theorem over its own proven model, into an
``Unverified`` that says why the intent cannot be stated for this arm, or into ``None``
when the intent does not apply to the arm (it is then omitted, never passed). A
renderer that raises, returns the wrong intent or reaches into another part's model is
reported as ``Unverified``, so a defect in the plan can never read as a pass.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts

__all__ = [
    "NOTHING",
    "PLAN_PARTS",
    "Ids",
    "PlanPart",
    "Theorem",
    "Unverified",
    "bend_bool",
    "foreign_aliases",
    "plan_part",
    "render_parts",
]

#: The id a target that names nothing renders as; no interned name ever reaches it.
NOTHING = 4294967295


@dataclass(frozen=True)
class Theorem:
    """``claim == True`` over the part's model, with the helpers it needs.

    ``partial`` names what the claim leaves out; the intent is then unverified even
    when the claim is proven, and failed when it is refuted.
    """

    name: str
    claim: str
    prelude: str
    partial: str | None = None


@dataclass(frozen=True)
class Unverified:
    name: str
    why: str
    #: The facts could not be read: the run raises on them, so the audit grades it an error.
    unread: bool = False


Rendered = Theorem | Unverified | None


class Ids:
    """Interns names as ``U32`` ids; one instance is shared by every part of a plan."""

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}

    def __call__(self, name: str) -> int:
        return self._ids.setdefault(name, len(self._ids))

    def lst(self, names: Iterable[str]) -> str:
        return "[" + ", ".join(str(self(n)) for n in sorted(names)) + "]"


def bend_bool(flag: bool) -> str:
    return "True{}" if flag else "False{}"


@dataclass(frozen=True)
class PlanPart:
    """One intent: the model it imports as ``alias`` (path under ``verification/bend``)."""

    name: str
    alias: str
    model_rel: str
    render: Callable[[ArmFacts, Ids], Rendered]


#: Every registered intent, in rendering order (the order the ``intents`` package imports them).
PLAN_PARTS: dict[str, PlanPart] = {}


def plan_part(name: str, *, alias: str, model: str) -> Callable[[Callable], Callable]:
    """Register ``fn(facts, ids) -> Theorem | Unverified | None`` as the intent ``name``."""

    def register(fn: Callable[[ArmFacts, Ids], Rendered]) -> Callable[[ArmFacts, Ids], Rendered]:
        if name in PLAN_PARTS:
            raise ValueError(f"plan part {name!r} is registered twice")
        owner = next((p.name for p in PLAN_PARTS.values() if p.alias == alias), None)
        if owner is not None:
            raise ValueError(f"plan part {name!r} reuses alias {alias!r} of {owner!r}")
        PLAN_PARTS[name] = PlanPart(name, alias, model, fn)
        return fn

    return register


def foreign_aliases(part: PlanPart, theorem: Theorem) -> set[str]:
    """Other parts' model aliases a theorem references; any one breaks the per-intent split."""
    others = {p.alias for p in PLAN_PARTS.values() if p.alias != part.alias}
    used = set(re.findall(r"(?<![\w.])([A-Z]\w*)\.\w", theorem.claim + "\n" + theorem.prelude))
    return used & others


def _checked(part: PlanPart, facts: ArmFacts, ids: Ids) -> Rendered:
    try:
        out = part.render(facts, ids)
    except Exception as exc:  # a renderer defect is reported, never read as a pass
        return Unverified(part.name, f"the renderer raised {type(exc).__name__}: {exc}")
    if out is None:
        return None
    if not isinstance(out, Theorem | Unverified) or out.name != part.name:
        return Unverified(part.name, f"the renderer returned {out!r:.80} for {part.name}")
    if isinstance(out, Theorem) and (foreign := foreign_aliases(part, out)):
        return Unverified(
            part.name, f"the theorem reaches models it does not own: {sorted(foreign)}"
        )
    return out


def render_parts(facts: ArmFacts) -> list[tuple[PlanPart, Theorem | Unverified]]:
    """Each applicable part's rendering, in registry order; inapplicable parts are omitted."""
    import spectramr.infrastructure.validation.plan_facts.intents  # noqa: F401  (registers)

    ids = Ids()
    out = []
    for part in PLAN_PARTS.values():
        rendered = _checked(part, facts, ids)
        if rendered is not None:
            out.append((part, rendered))
    return out
