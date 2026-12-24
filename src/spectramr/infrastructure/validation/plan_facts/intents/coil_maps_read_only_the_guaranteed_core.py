"""Coil maps read only the guaranteed core (``construct/calibration_region``).

Applies to arms whose model takes coil maps. An arm that declares ``guaranteed_core``
is a theorem over the proven admission: proven when its estimator box lies inside the
core every rung keeps, refuted when it reaches outside or the ladder keeps no core. An
arm on ``full_input_acs`` (the default, and the screen's override) calibrates from the
input's full box, so the intent is unverified for it, never passed; so is a declared
core the audit could not check against the ladder.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "coil_maps_read_only_the_guaranteed_core"

PRELUDE = """\
def cr_admitted(r: CR.Out) -> Bool:
  match r:
    case CR.Admitted{}:
      True{}
    case CR.NotChecked{}:
      False{}
    case CR.Refused{}:
      False{}
"""

_REGIONS = {
    None: "CR.Undeclared{}",
    "full_input_acs": "CR.FullInput{}",
    "guaranteed_core": "CR.GuaranteedCore{}",
}
_LADDERS = {
    "no_ladder": "CR.NoLadder{}",
    "unbuildable": "CR.Unbuildable{}",
    "no_core": "CR.NoCore{}",
    "no_axis": "CR.NoAxis{}",
}


def _ladder(core: Any) -> str:
    if core is None:  # the decision refused before it read the core
        return "CR.NoLadder{}"
    if core.status == "kept":
        return f"CR.Kept{{{core.height}, {core.width}, {core.side}}}"
    return _LADDERS[core.status]


@plan_part(NAME, alias="CR", model="construct/calibration_region/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    from spectramr.infrastructure.physics.calibration_core import (
        BOX_METHODS,
        NOT_CHECKED,
        historical_region_notice,
    )

    c = facts.calibration
    if c is None:
        return None
    if c.errors:
        return Unverified(NAME, f"the calibration facts could not be read: {c.errors[0][1]}", unread=True)
    region = None if c.region is None else str(c.region)
    if region in (None, "full_input_acs"):
        return Unverified(NAME, historical_region_notice(region, c.method, c.acs_size))
    if c.outcome == NOT_CHECKED:
        return Unverified(NAME, c.reason or "guaranteed_core is declared but not checked")
    box = bend_bool(c.method in BOX_METHODS)
    outcome = (
        f"CR.admission(True{{}}, {_REGIONS.get(region, 'CR.OtherRegion{}')}, {box}, "
        f"{c.acs_size or 0}, {_ladder(c.core)})"
    )
    return Theorem(NAME, f"cr_admitted({outcome})", PRELUDE)
