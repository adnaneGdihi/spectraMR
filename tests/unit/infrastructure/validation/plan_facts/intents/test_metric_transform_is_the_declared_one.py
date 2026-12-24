"""``metric_transform_is_the_declared_one``: the declared transform, judged by the C7 model."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts.intents.metric_transform_is_the_declared_one import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.metric_transform import MetricTransformFact
from spectramr.infrastructure.validation.plan_facts.plan_bend import check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean

MODELS_ROOT = Path(__file__).resolve().parents[6] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
_IMPL = ("ifft_magnitude", "ifft_sense_adjoint", "magnitude")


def _arm(train, score, suppressed=False, **kw):
    fact = MetricTransformFact(train, score, suppressed, None, _IMPL, None, **kw)
    return replace(clean(), metric_transform=fact)


def test_an_arm_declaring_nothing_is_not_judged() -> None:
    assert render(clean(), Ids()) is None


def test_a_scoring_declaration_is_the_target() -> None:
    out = render(_arm(None, "ifft_sense_adjoint"), Ids())
    assert isinstance(out, Theorem) and out.name == NAME
    assert out.claim == "mt_declared(MT.resolve(False{}, None{}, None{}, Some{2}, 0, 3), 2)"


def test_a_lone_training_declaration_targets_the_default() -> None:
    out = render(_arm("none", None), Ids())
    assert out.claim == "mt_default(MT.resolve(False{}, None{}, Some{0}, None{}, 0, 3), 0)"


def test_an_unreadable_fact_is_unverified_not_passed() -> None:
    out = render(_arm(None, None, errors=(("inputs", "TypeError: x"),)), Ids())
    assert isinstance(out, Unverified) and "TypeError" in out.why


@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
@pytest.mark.parametrize(
    ("train", "score", "suppressed", "proven"),
    [
        (None, "ifft_magnitude", False, True),
        ("IFFT_Magnitude", "ifft_magnitude", False, True),
        ("none", None, False, True),
        (None, "ifft_magnitude", True, True),
        ("ifft_sense_adjoint", "ifft_magnitude", False, False),
        ("magnitude", None, False, False),
        (None, "fft", False, False),
    ],
    ids=["declared", "agree", "restates_default", "suppressed", "disagree", "lone", "unknown"],
)
def test_the_model_proves_or_refutes_the_declaration(train, score, suppressed, proven) -> None:
    verdict = check_plan(_arm(train, score, suppressed), MODELS_ROOT)
    assert (NAME in verdict.passed) is proven and (NAME in verdict.failed) is not proven
