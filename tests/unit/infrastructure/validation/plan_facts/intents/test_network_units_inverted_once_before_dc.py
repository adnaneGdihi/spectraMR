"""``network_units_inverted_once_before_dc``: the arm's seats, judged by the proven seat model."""

from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts.facts import SeatFact
from spectramr.infrastructure.validation.plan_facts.intents.network_units_inverted_once_before_dc import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_bend import check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    PLAN_PARTS,
    Ids,
    Theorem,
    Unverified,
    render_parts,
)
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean, kspace

MODELS_ROOT = Path(__file__).resolve().parents[6] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
_C0 = SeatFact(
    units="none",
    pure=True,
    log_compress=True,
    sigma_supplied=True,
    backbone=(False, False, False, False, True, True),
    seats=("log1p",),
)


def test_an_arm_without_the_generator_omits_the_intent() -> None:
    assert render(replace(clean(), seat=None), Ids()) is None


def test_an_unreadable_seat_is_unverified() -> None:
    out = render(replace(clean(), seat=SeatFact(error="ValueError: x")), Ids())
    assert isinstance(out, Unverified) and "ValueError" in out.why


def test_the_plan_seats_are_the_claim() -> None:
    out = render(replace(clean(), seat=_C0), Ids())
    assert isinstance(out, Theorem) and out.name == NAME and out.claim.endswith(", [3])")


def test_its_helpers_do_not_collide_with_the_other_parts() -> None:
    rendered = [t for _, t in render_parts(replace(kspace(), seat=_C0)) if isinstance(t, Theorem)]
    defs = [d for t in rendered for d in re.findall(r"^def (\w+)\(", t.prelude, re.M)]
    assert len(defs) == len(set(defs)) and len(rendered) == len(PLAN_PARTS)


@pytest.mark.formal
@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
@pytest.mark.parametrize(
    ("seat", "holds"),
    [
        (_C0, True),
        (replace(_C0, seats=("image_ifft",)), False),
        (replace(_C0, seats=None, refusal=("LogcLoader",), loader_log=True), False),
        (replace(_C0, seats=None, refusal=("LogcBackbone",)), False),
    ],
    ids=["c0_holds", "seats_disagree_with_the_model", "refused_plan", "refused_by_python_only"],
)
def test_the_kernel_proves_only_the_plan_the_model_opens(seat: SeatFact, holds: bool) -> None:
    verdict = check_plan(replace(clean(), seat=seat), MODELS_ROOT, verdict=False)
    assert (NAME in verdict.passed) is holds and (NAME in verdict.failed) is not holds
