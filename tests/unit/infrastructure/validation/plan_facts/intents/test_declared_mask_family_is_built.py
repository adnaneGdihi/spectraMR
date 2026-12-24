"""``declared_mask_family_is_built``: the declared mask family, judged by the C4 sampling rule."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts.intents.declared_mask_family_is_built import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_bend import check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from spectramr.infrastructure.validation.plan_facts.undersampling import UndersamplingFact
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean

MODELS_ROOT = Path(__file__).resolve().parents[6] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()


def _arm(block, kwargs, schema_value="variable_density", **fact):
    surfaces = (
        ("mask_type", block, kwargs, schema_value if block is None else block, "variable_density"),
        ("schedule_type", None, None, None, "power_law"),
        ("mask_direction", None, None, None, None),
        ("enforce_nested", None, None, False, False),
        ("phase_encode_axis", None, None, None, None),
    )
    if block is not None and kwargs is not None and block != kwargs:
        fact.setdefault("refusal", "declare the same sampling fact with different values")
    elif "refusal" not in fact:
        fact.setdefault("family", block or kwargs or schema_value)
    built = None if fact.get("refusal") else (("mask_type", block or kwargs or schema_value),)
    return replace(clean(), undersampling=UndersamplingFact(surfaces, built, **fact))


def test_a_model_without_the_fact_is_not_judged() -> None:
    assert render(clean(), Ids()) is None


def test_a_declared_family_is_a_theorem_over_the_rule() -> None:
    out = render(_arm("density_nested", None), Ids())
    assert isinstance(out, Theorem) and out.name == NAME
    assert out.claim.startswith("built_as(U.resolve_field(Some{")


def test_an_undeclared_family_is_unverified_not_passed() -> None:
    out = render(_arm(None, None), Ids())
    assert isinstance(out, Unverified) and "variable_density" in out.why


def test_a_family_no_sampler_registers_is_unverified_not_passed() -> None:
    unregistered = _arm("densty_nested", None, family=None, errors=(("family", "ValueError: x"),))
    out = render(unregistered, Ids())
    assert isinstance(out, Unverified) and "registered" in out.why


def test_a_refusal_of_another_fact_is_unverified_not_passed() -> None:
    out = render(_arm("density_nested", None, refusal="phase_encode_axis is declared twice"), Ids())
    assert isinstance(out, Unverified) and "declared twice" in out.why


def test_unreadable_surfaces_are_unverified() -> None:
    fact = UndersamplingFact((), None, errors=(("generator_kwargs", "ValueError: x"),))
    assert isinstance(render(replace(clean(), undersampling=fact), Ids()), Unverified)


@pytest.mark.formal
@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
@pytest.mark.parametrize(
    ("block", "kwargs", "failed"),
    [
        ("density_nested", None, ()),
        (None, "random", ()),
        ("random", "random", ()),
        ("density_nested", "random", (NAME,)),
    ],
    ids=["block", "kwargs", "agree", "disagree"],
)
def test_the_kernel_fails_only_a_disagreeing_declaration(block, kwargs, failed) -> None:
    verdict = check_plan(_arm(block, kwargs), MODELS_ROOT, verdict=False)
    assert verdict.failed == failed, verdict.output
    assert (NAME in verdict.passed) is (not failed)
