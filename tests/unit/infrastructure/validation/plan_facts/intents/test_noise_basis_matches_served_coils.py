"""``noise_basis_matches_served_coils``: the coil-basis flags, judged by the proven admission."""

from __future__ import annotations

from dataclasses import replace

from spectramr.infrastructure.validation.plan_facts.intents.noise_basis_matches_served_coils import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean


def test_every_flag_is_passed_to_the_model_in_order() -> None:
    out = render(clean(), Ids())
    assert isinstance(out, Theorem) and out.name == NAME
    flags = ", ".join("True{}" if v else "False{}" for _, v in clean().coil_basis.flags)
    assert out.claim == f"CB.admit({flags})"


def test_an_arm_without_the_fact_omits_the_intent() -> None:
    assert render(replace(clean(), coil_basis=None), Ids()) is None
