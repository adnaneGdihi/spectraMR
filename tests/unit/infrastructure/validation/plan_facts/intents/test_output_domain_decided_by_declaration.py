"""``output_domain_decided_by_declaration``: the generator's output domain, as a theorem."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts.intents.output_domain_decided_by_declaration import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_bend import check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import (
    C0_OUTPUT_DOMAIN,
    clean,
    kspace,
)

MODELS_ROOT = Path(__file__).resolve().parents[6] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()


def _arm(**fields):
    return replace(kspace(), output_domain=replace(C0_OUTPUT_DOMAIN, **fields))


#: A target_domain naming no domain: the decision refuses.
UNKNOWN = {"target": "complex", "domain": None, "tier": None, "refusal": "not a domain"}
#: Nothing declares the domain: the loader decides.
GUESSED = {"registration": "absent", "listed_kspace": False, "tier": 6}


def test_an_arm_without_the_fact_is_not_judged() -> None:
    assert render(clean(), Ids()) is None


def test_a_registration_is_a_theorem_over_the_decision() -> None:
    out = render(kspace(), Ids())
    assert isinstance(out, Theorem) and out.name == NAME
    assert out.claim.startswith("od_by_declaration(OD.decide(OD.Undeclared{}, OD.Registers{")
    assert out.claim.endswith("OD.LossSays{OD.Kspace{}}), OD.Kspace{})")


def test_a_declared_target_is_the_expected_domain() -> None:
    out = render(_arm(target="Image", domain="image", tier=1), Ids())
    assert isinstance(out, Theorem) and "OD.Says{OD.Image{}}" in out.claim
    assert out.claim.endswith(", OD.Image{})")


def test_a_guess_is_unverified_not_passed() -> None:
    out = render(_arm(**GUESSED), Ids())
    assert isinstance(out, Unverified) and "the loader's domain decides 'kspace'" in out.why


def test_an_ambiguous_registration_is_unverified() -> None:
    out = render(_arm(registration="ambiguous", domain="image", tier=4), Ids())
    assert isinstance(out, Unverified) and "no single output domain" in out.why


def test_unreadable_facts_are_unverified() -> None:
    out = render(_arm(errors=(("loader", "ValueError: x"),)), Ids())
    assert isinstance(out, Unverified) and "ValueError" in out.why


@pytest.mark.formal
@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
@pytest.mark.parametrize(
    ("fields", "status"),
    [({}, "passed"), (UNKNOWN, "failed"), (GUESSED, "unverified")],
    ids=["registered", "unknown_target", "guessed"],
)
def test_the_kernel_decides_the_row(fields, status) -> None:
    verdict = check_plan(_arm(**fields), MODELS_ROOT, verdict=False)
    rows = {
        "passed": verdict.passed,
        "failed": verdict.failed,
        "unverified": verdict.unverified,
    }
    assert NAME in rows[status], verdict.output
