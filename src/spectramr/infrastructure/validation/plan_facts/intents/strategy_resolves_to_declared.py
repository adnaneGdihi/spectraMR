"""The strategy the arm declares is the class the strategy ladder resolves (``dispatch/strategy_selection``)."""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    NOTHING,
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "strategy_resolves_to_declared"

PRELUDE = """\
def named(p: S.Pick, +s: U32) -> Bool:
  match p:
    case S.ByTable{+n}:
      U32.is_eq(n, s)
    case S.ByPlugin{+n}:
      U32.is_eq(n, s)
    case S.ByPath{+n}:
      U32.is_eq(n, s)
    case S.Refused{}:
      False{}
"""


@plan_part(NAME, alias="S", model="dispatch/strategy_selection/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified:
    s = facts.strategy
    if s is None:
        return Unverified(NAME, "the arm has no strategy fact")
    declared = s.strategy_class or s.training_mode

    def maybe(n: str | None) -> str:
        return f"Some{{{i(n)}}}" if n else "None{}"

    pick = (
        f"S.select({maybe(s.strategy_class)}, {maybe(s.training_mode)}, {bend_bool(s.agree)}, "
        f"{i.lst(s.in_table)}, {i.lst(s.table_imports)}, {i.lst(s.plugins)}, "
        f"{i.lst(s.plugin_imports)}, {i.lst(s.importable_paths)})"
    )
    target = i(declared) if declared else NOTHING
    return Theorem(NAME, f"named({pick}, {target})", PRELUDE)
