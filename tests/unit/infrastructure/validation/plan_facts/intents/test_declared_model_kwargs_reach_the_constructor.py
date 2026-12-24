"""``declared_model_kwargs_reach_the_constructor``: every key, judged by the acceptance model."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts.intents.declared_model_kwargs_reach_the_constructor import (
    NAME,
    decide_call,
    note,
    render,
)
from spectramr.infrastructure.validation.plan_facts.model_kwargs import KeyFacts, ModelKwargsFact
from spectramr.infrastructure.validation.plan_facts.plan_bend import check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean

MODELS_ROOT = Path(__file__).resolve().parents[6] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
_OK = KeyFacts("k", "NoRecord", "Unclaimed", "DeclaredParam")


def _arm(*keys: KeyFacts):
    return replace(clean(), model_kwargs=ModelKwargsFact(tuple(keys)))


def test_an_arm_without_the_fact_or_keys_is_not_judged() -> None:
    assert render(clean(), Ids()) is None
    assert render(_arm(), Ids()) is None


def test_an_unreadable_fact_is_unverified_not_passed() -> None:
    fact = ModelKwargsFact(errors=(("facts", "ValueError: x"),))
    out = render(replace(clean(), model_kwargs=fact), Ids())
    assert isinstance(out, Unverified) and "ValueError" in out.why


def test_the_term_carries_every_fact() -> None:
    assert decide_call(KeyFacts("k", "MovedRec", "Claimed", "UndeclaredParam")) == (
        "MA.decide(MA.Facts{MA.Authored{}, MA.TopKey{}, MA.MovedRec{}, MA.Claimed{}, "
        "MA.UndeclaredParam{}, MA.UndeclaredParam{}, False{}})"
    )


def test_an_unverified_key_is_named_in_a_note_never_partial() -> None:
    swallowed = KeyFacts("a", "NoRecord", "Unclaimed", "SwallowedParam")
    out = render(_arm(swallowed, _OK), Ids())
    assert isinstance(out, Theorem) and out.partial is None
    assert out.prelude.startswith(f"# {NAME}: accepted unverified, a **kwargs constructor takes: a\n")
    assert out.claim.startswith("none_refused([MA.decide(")
    clean_out = render(_arm(_OK), Ids())
    assert clean_out.partial is None and not clean_out.prelude.startswith("#")


def test_a_swallowed_key_that_is_refused_anyway_is_not_a_note() -> None:
    assert note(_arm(KeyFacts("a", "NoRecord", "Claimed", "SwallowedParam")).model_kwargs) is None


@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
@pytest.mark.parametrize(
    ("key", "verdict"),
    [
        (KeyFacts("k", "NoRecord", "Unclaimed", "DeclaredParam"), "passed"),
        (KeyFacts("k", "NoRecord", "Unclaimed", "SwallowedParam"), "passed"),
        (KeyFacts("k", "SsotCopy", "Claimed", "DeclaredParam"), "failed"),
        (KeyFacts("k", "NoRecord", "Unclaimed", "UndeclaredParam"), "failed"),
        (KeyFacts("k", "MovedRec", "Unclaimed", "DeclaredParam"), "failed"),
        (KeyFacts("k", "NoRecord", "Contradicted", "DeclaredParam"), "failed"),
    ],
    ids=["declared", "swallowed", "ssot_copy", "undeclared", "moved", "contradicted"],
)
def test_the_model_proves_or_refutes_the_keys(key, verdict) -> None:
    out = check_plan(_arm(key), MODELS_ROOT)
    assert NAME in getattr(out, verdict), (out.passed, out.failed, out.unverified)


_IN = MODELS_ROOT.parents[1] / "experiments" / "inprogress"


@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
def test_a_named_arm_passes() -> None:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.validation.plan_facts import extract_facts

    arm = "kspace_filling/relaunch_c0/experiment_11_c0.yaml"
    out = check_plan(extract_facts(TrainingSettings.from_yaml(_IN / arm)), MODELS_ROOT)
    assert NAME in out.passed and NAME not in out.unverified, (out.failed, out.unverified)
