"""Every active declared loss reaches the objective (``contribute/loss_lists``)."""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "declared_losses_reach"

PRELUDE = """\
def passes(o: L.Outcome) -> Bool:
  match o:
    case L.Passes{}:
      True{}
    case L.Warns{}:
      False{}
    case L.Fails{}:
      False{}
"""

_FOLD = {True: "L.Folds{}", False: "L.Drops{}", None: "L.Unknown{}"}


@plan_part(NAME, alias="L", model="contribute/loss_lists/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified:
    lo = facts.losses
    if lo is None:
        return Unverified(NAME, "the arm has no loss fact")
    # An entry on a list the strategy has not declared is unverified, never proven.
    known = [e for e in lo.entries if e[4] is not None or e[2] in lo.inline]
    partial = None
    if len(known) < len(lo.entries):
        lists = sorted({e[0] for e in lo.entries if e not in known})
        partial = f"the strategy declares no folding for {', '.join(lists)}"
    inline = i.lst("loss:" + n for n in lo.inline)
    # Every entry is on: the facts keep only nonzero-weight entries.
    verdicts = ", ".join(
        f"L.verdict(L.Entry{{{k}, {i('loss:' + canon)}, {bend_bool(reg)}, {_FOLD[f]}, True{{}}}}, "
        f"{inline})"
        for k, (_lst, _raw, canon, reg, f) in enumerate(known)
    )
    # The witness's own proven verdict; not on the legacy baseline, so unverified fails.
    return Theorem(NAME, f"passes(L.report([{verdicts}], False{{}}))", PRELUDE, partial)
