"""The metrics are computed under the transform the arm declares (``measure/metric_transform``).

Applies to an arm declaring ``metrics.transform`` or ``validation.scoring.output_transform``;
an arm declaring neither scores under the schema default, which is not a declaration, so
the intent is omitted. The target is the declaration: ``domain: none`` runs nothing, else
the scoring key when declared, else the schema default that a lone ``metrics.transform``
must restate. A disagreement or an unregistered name refutes it.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.metric_transform import transform_ids
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "metric_transform_is_the_declared_one"

_KINDS = ("Suppressed", "ByCaller", "Declared", "Default", "Disagreed", "Unknown")


def _is(kind: str) -> str:
    rows = []
    for c in _KINDS:
        hit = "U32.is_eq(x, v)" if c == kind else "False{}"
        if c in ("ByCaller", "Declared", "Default"):
            rows.append(f"    case MT.{c}{{+x}}:\n      {hit}")
        else:
            rows.append(f"    case MT.{c}{{}}:\n      {'True{}' if c == kind else 'False{}'}")
    return f"def mt_{kind.lower()}(o: MT.Out, +v: U32) -> Bool:\n  match o:\n" + "\n".join(rows)


PRELUDE = "\n\n".join(_is(k) for k in ("Suppressed", "Declared", "Default")) + "\n"


def numbering(implemented: tuple[str, ...]) -> Any:
    """A name -> id function: 0 none, 1..k registered, k+1.. each unregistered name."""
    from spectramr.infrastructure.training.utils.metric_transform import (
        canonical_metric_transform,
    )

    ids: dict[str | None, int] = transform_ids(implemented)

    def of(raw: Any) -> int:
        return ids.setdefault(canonical_metric_transform(raw), len(ids))

    return of


def maybe(of: Any, raw: Any) -> str:
    return "None{}" if raw is None else f"Some{{{of(raw)}}}"


@plan_part(NAME, alias="MT", model="measure/metric_transform/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    del i  # the model numbers names itself: 0 none, 1..k registered
    f = facts.metric_transform
    if f is None:
        return None
    if f.errors:
        return Unverified(NAME, f"the transform declarations could not be read: {f.errors[0][1]}", unread=True)
    of = numbering(f.implemented)
    d, k = of(f.default), len(f.implemented)
    call = (
        f"MT.resolve({bend_bool(f.suppressed)}, None{{}}, {maybe(of, f.training)}, "
        f"{maybe(of, f.scoring)}, {d}, {k})"
    )
    if f.suppressed:
        return Theorem(NAME, f"mt_suppressed({call}, 0)", PRELUDE)
    if f.scoring is not None:
        return Theorem(NAME, f"mt_declared({call}, {of(f.scoring)})", PRELUDE)
    return Theorem(NAME, f"mt_default({call}, {d})", PRELUDE)
