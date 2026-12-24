"""``declared_dc_method_is_built_in_its_noise_basis``: the DC plan, judged against the declaration."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts.dc import DCFact
from spectramr.infrastructure.validation.plan_facts.intents.declared_dc_method_is_built_in_its_noise_basis import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_bend import MODELS_ROOT, check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import (
    PLANTED_DC,
    clean,
    kspace,
)

_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
needs_bend = pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")


def test_an_arm_without_a_dc_fact_omits_the_intent() -> None:
    assert render(clean(), Ids()) is None


def test_the_guard_is_judged_in_its_sources_basis() -> None:
    out = render(kspace(), Ids())
    assert isinstance(out, Theorem) and out.name == NAME and out.partial is None
    assert out.claim.startswith(
        "dcs_built(DCS.plan(DCS.Committed{}, True{}, DCS.Declared{DCS.Guard{}}"
    )
    assert out.claim.endswith("dcs_bidx(dcs_guard_basis(DCS.Committed{})))")


def test_declared_off_is_judged_as_building_nothing() -> None:
    facts = replace(kspace(), dc=replace(kspace().dc, use_dc=False))
    assert render(facts, Ids()).claim.startswith("dcs_off(")


def test_a_dc_owning_backbone_is_partial_never_a_pass() -> None:
    facts = replace(kspace(), dc=replace(kspace().dc, declared="hard", backbone_owns_dc=True))
    out = render(facts, Ids())
    assert out.claim.startswith("dcs_by_backbone(") and out.partial


def test_unreadable_kwargs_are_unverified() -> None:
    facts = replace(clean(), dc=DCFact(errors=(("kwargs", "ValueError: x"),)))
    assert isinstance(render(facts, Ids()), Unverified)


@pytest.mark.formal
@needs_bend
def test_the_kspace_arm_proves_the_intent() -> None:
    verdict = check_plan(kspace(), MODELS_ROOT, verdict=False)
    assert NAME in verdict.passed, verdict.output


def test_the_off_grid_method_is_judged_without_a_basis() -> None:
    facts = replace(kspace(), dc=replace(kspace().dc, declared="nufft_sample", off_grid=True))
    out = render(facts, Ids())
    assert out.claim.startswith("dcs_built(DCS.plan(DCS.Committed{}, True{}, DCS.Declared{DCS.NufftSample{}}")
    assert out.claim.endswith(", True{}), 9, 0)")


@pytest.mark.formal
@needs_bend
def test_an_off_grid_arm_proves_the_intent() -> None:
    facts = replace(kspace(), dc=replace(kspace().dc, declared="nufft_sample", off_grid=True))
    verdict = check_plan(facts, MODELS_ROOT, verdict=False)
    assert NAME in verdict.passed, verdict.output


@pytest.mark.formal
@needs_bend
@pytest.mark.parametrize("case", sorted(PLANTED_DC))
def test_a_planted_dc_declaration_fails_exactly_this_intent(case: str) -> None:
    verdict = check_plan(PLANTED_DC[case](kspace()), MODELS_ROOT, verdict=False)
    assert verdict.failed == (NAME,), verdict.output
