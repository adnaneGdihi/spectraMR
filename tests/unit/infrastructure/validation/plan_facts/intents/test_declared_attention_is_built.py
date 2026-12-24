"""``declared_attention_is_built``: the declared attention, judged by the C8 model."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts.attention import AttentionFact, name_facts
from spectramr.infrastructure.validation.plan_facts.intents.declared_attention_is_built import (
    NAME,
    decide_call,
    render,
    width,
)
from spectramr.infrastructure.validation.plan_facts.plan_bend import check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean

MODELS_ROOT = Path(__file__).resolve().parents[6] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()


def _arm(declared, backbone="complex_unet", pure=True, conv=False, out=8, **kw):
    fact = AttentionFact(backbone, declared, pure, conv, out, name_facts(declared), **kw)
    return replace(clean(), attention=fact)


def test_an_arm_without_the_fact_or_a_declaration_is_not_judged() -> None:
    assert render(clean(), Ids()) is None
    assert render(_arm(None), Ids()) is None


def test_the_claim_carries_the_registry_facts_and_the_width() -> None:
    out = render(_arm("spatial", backbone="unet", pure=False, out=2), Ids())
    assert isinstance(out, Theorem) and out.name == NAME
    assert out.claim == (
        "as_built(AS.decide(AS.Says{AS.Name{AS.Plain{}, True{}, False{}, True{}, False{}, "
        "True{}}}, AS.Unet{}, False{}, False{}, AS.Thin{}))"
    )


@pytest.mark.parametrize(("out", "cls"), [(None, "Outside"), (3, "Thin"), (4, "Wide"), (8, "Wide")])
def test_the_width_class_is_two_complex_coils(out, cls) -> None:
    assert width(out) == f"AS.{cls}{{}}"


def test_names_outside_the_registry_and_the_backbone_table() -> None:
    assert decide_call(_arm("SELF", backbone="dit").attention).startswith(
        "AS.decide(AS.Unregistered{}, AS.OtherBackbone{}"
    )


def test_an_unreadable_fact_is_unverified_not_passed() -> None:
    fact = AttentionFact(errors=(("kwargs", "ValueError: x"),))
    out = render(replace(clean(), attention=fact), Ids())
    assert isinstance(out, Unverified) and "ValueError" in out.why


@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
@pytest.mark.parametrize(
    ("declared", "backbone", "pure", "out", "proven"),
    [
        ("dual_domain", "complex_unet", True, 8, True),
        ("dual_domain", "complex_unet", True, 2, True),
        ("cross_contrast_olmpa", "complex_unet", True, 8, True),
        ("none", "dit", True, 8, True),
        ("bridge_only", "complex_unet", True, 8, True),
        ("bridge_only", "complex_unet", True, 2, False),
        ("self", "dit", True, 8, False),
        ("spatial", "complex_unet", True, 8, False),
        ("no_such_attention", "complex_unet", True, 8, False),
    ],
    ids=[
        "blocks", "knee_recorded", "bottleneck", "seamless_none", "bridge_only",
        "bridge_only_narrow", "seamless_refused", "half_registered", "unregistered",
    ],
)  # fmt: skip
def test_the_model_proves_or_refutes_the_declaration(declared, backbone, pure, out, proven) -> None:
    verdict = check_plan(_arm(declared, backbone, pure, False, out), MODELS_ROOT)
    assert (NAME in verdict.passed) is proven and (NAME in verdict.failed) is not proven
