"""The mask family the arm declares is the one it builds (``construct/undersampling_resolution``).

Applies to ``kspace_cold_diffusion`` arms only. An arm that declares the family on no
surface builds a default; that is not a declaration being honoured, so the intent is
unverified rather than passed.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    plan_part,
)

NAME = "declared_mask_family_is_built"

PRELUDE = """\
def built_as(r: U.Out, +v: U32) -> Bool:
  match r:
    case U.Built{+x}:
      U32.is_eq(x, v)
    case U.Omitted{}:
      False{}
    case U.Refused{}:
      False{}
"""


@plan_part(NAME, alias="U", model="construct/undersampling_resolution/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    u = facts.undersampling
    if u is None:
        return None
    if u.errors and not u.surfaces:
        return Unverified(NAME, f"the sampling surfaces could not be read: {u.errors[0][1]}", unread=True)
    _, block, kwargs, schema_value, literal = u.surface("mask_type")
    if block is None and kwargs is None:
        default = literal if schema_value is None else schema_value
        return Unverified(
            NAME, f"no surface declares acceleration_type; the default {default!r} builds"
        )
    disagree = block is not None and kwargs is not None and block != kwargs
    # The rule cannot see a refusal of another fact, or a family no accelerator registers.
    if u.refusal is not None and not disagree:
        return Unverified(NAME, f"the resolver refuses another sampling fact: {u.refusal}")
    if u.refusal is None and u.family is None:
        why = dict(u.errors).get("family", "no family was resolved")
        return Unverified(NAME, f"the declared family builds no registered sampler: {why}")

    def maybe(v: Any) -> str:
        return "None{}" if v is None else f"Some{{{i(f'mask_type={v!r}')}}}"

    declared = block if block is not None else kwargs
    outcome = (
        f"U.resolve_field({maybe(block)}, {maybe(kwargs)}, {maybe(schema_value)}, {maybe(literal)})"
    )
    return Theorem(NAME, f"built_as({outcome}, {i(f'mask_type={declared!r}')})", PRELUDE)
