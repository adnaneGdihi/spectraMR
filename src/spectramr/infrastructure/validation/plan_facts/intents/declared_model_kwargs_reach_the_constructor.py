"""Declared model_kwargs are accepted by the constructor (``construct/model_kwarg_acceptance``).

Applies to a k-space cold-diffusion arm that declares ``model.model_kwargs``. The claim is a
theorem over the proven decision, stated per key from the facts the judge reads: refuted
when any key is refused, proven otherwise. Under Article 8.3 (model_kwargs go to the
constructor only) a key is accepted iff the constructor's schema declares it, after
relocation; a relocation record, an owner outside the constructor, a contradicting
model.<key> or an undeclared name refuses it. A key a ``**kwargs`` constructor takes without
naming it is accepted unverified, so the claim is proven with a note that names it, never
left partial. The note is a comment in the rendered PLAN text.
"""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.model_kwargs import KeyFacts, ModelKwargsFact
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    plan_part,
)

NAME = "declared_model_kwargs_reach_the_constructor"

PRELUDE = """\
def not_refused(+o: MA.Out) -> Bool:
  match o:
    case MA.Refused{+w}:
      False{}
    case MA.Accepted{}:
      True{}
    case MA.Unverified{}:
      True{}
    case MA.Kept{}:
      True{}
    case MA.Lifted{+x}:
      True{}
    case MA.Dropped{+x}:
      True{}
    case MA.Raised{}:
      False{}

def none_refused(os: +List<MA.Out>) -> Bool:
  match os:
    case Nil{}:
      True{}
    case Con{+h, +t}:
      Bool.and(not_refused(h), none_refused(t))
"""

#: The decl a ``**kwargs`` constructor swallows: accepted, but nothing checks the key is read.
UNVERIFIED = "SwallowedParam"


def decide_call(key: KeyFacts) -> str:
    """``MA.decide`` applied to one authored top-level key's facts."""
    head = "MA.Authored{}, MA.TopKey{}"
    body = f"MA.{key.rec}{{}}, MA.{key.claim}{{}}, MA.{key.decl}{{}}, MA.{key.decl}{{}}, False{{}}"
    return f"MA.decide(MA.Facts{{{head}, {body}}})"


@plan_part(NAME, alias="MA", model="construct/model_kwarg_acceptance/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    del i  # the model takes each key's facts, not an id
    f = facts.model_kwargs
    if f is None:
        return None
    if f.errors:
        return Unverified(
            NAME, f"the model_kwargs facts could not be read: {f.errors[0][1]}", unread=True
        )
    if not f.keys:
        return None
    calls = ", ".join(decide_call(k) for k in f.keys)
    why = note(f)
    prelude = PRELUDE if why is None else f"# {NAME}: {why}\n{PRELUDE}"
    return Theorem(NAME, f"none_refused([{calls}])", prelude)


def note(fact: ModelKwargsFact) -> str | None:
    """The keys a proven claim accepts unverified, or ``None`` when the schema names every key."""
    swallowed = [k.key for k in fact.keys if k.decl == UNVERIFIED and k.claim == "Unclaimed"]
    return f"accepted unverified, a **kwargs constructor takes: {', '.join(swallowed)}" if swallowed else None
