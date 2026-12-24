"""``metrics.compute`` selects a measurable metric set (``measure/metric_selection``)."""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "declared_metrics_measured"

PRELUDE = """\
def measured(p: MS.Pick) -> Bool:
  match p:
    case MS.Chosen{+ns}:
      True{}
    case MS.Raise{}:
      False{}
"""


@plan_part(NAME, alias="MS", model="measure/metric_selection/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified:
    m = facts.metrics
    if m is None:
        return Unverified(NAME, "the arm has no metric fact")
    names = ", ".join(
        f"MS.Name{{{i('metric:' + n)}, {i('canon:' + c)}, {bend_bool(r)}}}" for n, c, r in m.compute
    )
    flags = ", ".join(
        f"MS.Flag{{{i('metric:' + n)}, {bend_bool(on)}, {bend_bool(r)}}}" for n, on, r in m.flags
    )
    return Theorem(NAME, f"measured(MS.select([{names}], [{flags}]))", PRELUDE)
