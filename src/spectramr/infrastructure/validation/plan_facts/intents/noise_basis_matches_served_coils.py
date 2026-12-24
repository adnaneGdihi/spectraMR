"""The arm is served and scored in the coil basis its noise level describes (``declare/coil_basis_admissibility``)."""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    bend_bool,
    plan_part,
)

NAME = "noise_basis_matches_served_coils"


@plan_part(NAME, alias="CB", model="declare/coil_basis_admissibility/model.bend")
def render(facts: ArmFacts, _ids: Ids) -> Theorem | None:
    cb = facts.coil_basis
    if cb is None:  # not a k-space cold-diffusion arm: the intent does not apply
        return None
    args = ", ".join(bend_bool(v) for _, v in cb.flags)
    return Theorem(NAME, f"CB.admit({args})", "")
