"""``coil_maps_read_only_the_guaranteed_core``: the audit's calibration admission, as a theorem."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.physics.calibration_core import CoreReading, calibration_admission
from spectramr.infrastructure.validation.plan_facts.calibration import CalibrationFact
from spectramr.infrastructure.validation.plan_facts.intents.coil_maps_read_only_the_guaranteed_core import (
    NAME,
    render,
)
from spectramr.infrastructure.validation.plan_facts.plan_bend import check_plan
from spectramr.infrastructure.validation.plan_facts.plan_parts import Ids, Theorem, Unverified
from tests.unit.infrastructure.validation.plan_facts.plan_cases import clean, kspace

MODELS_ROOT = Path(__file__).resolve().parents[6] / "verification" / "bend"
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
_KEPT = CoreReading("kept", height=256, width=256, side=5)


def _arm(
    region="guaranteed_core", method="power_iter", acs=5, core=_KEPT, outcome="admitted", why=None
):
    return replace(kspace(), calibration=CalibrationFact(region, method, acs, core, outcome, why))


def test_a_model_without_coil_maps_is_not_judged() -> None:
    assert render(clean(), Ids()) is None


def test_a_declared_core_is_a_theorem_over_the_admission() -> None:
    out = render(_arm(), Ids())
    assert isinstance(out, Theorem) and out.name == NAME
    assert "CR.GuaranteedCore{}, True{}, 5, CR.Kept{256, 256, 5}" in out.claim


@pytest.mark.parametrize("region", ["full_input_acs", None])
def test_the_full_input_region_is_unverified_not_passed(region) -> None:
    out = render(_arm(region=region, acs=24, core=None, outcome="not_checked"), Ids())
    assert isinstance(out, Unverified) and "24 box" in out.why


@pytest.mark.parametrize(
    ("method", "core", "why"),
    [("rss", None, "reads no centred box"), ("power_iter", CoreReading("no_ladder"), "no mask")],
)
def test_a_core_the_audit_did_not_check_is_unverified(method, core, why) -> None:
    """The row's reason is the admission's, the message the runtime raises for these facts."""
    admission = calibration_admission(True, "guaranteed_core", lambda: (method, 5), lambda: core)
    out = render(_arm(method=method, core=core, outcome="not_checked", why=admission.reason), Ids())
    assert isinstance(out, Unverified) and out.why == admission.reason and why in out.why


def test_unreadable_facts_are_unverified() -> None:
    fact = CalibrationFact(None, None, None, None, None, errors=(("admission", "ValueError: x"),))
    assert isinstance(render(replace(kspace(), calibration=fact), Ids()), Unverified)


@pytest.mark.formal
@pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")
@pytest.mark.parametrize(
    ("acs", "core", "failed"),
    [
        (5, _KEPT, ()),
        (6, _KEPT, (NAME,)),
        (5, CoreReading("no_core", "x"), (NAME,)),
        (5, CoreReading("unbuildable", "x"), (NAME,)),
    ],
    ids=["inside", "one_line_over", "no_core", "unbuildable"],
)
def test_the_kernel_fails_a_box_outside_the_core_or_a_missing_core(acs, core, failed) -> None:
    verdict = check_plan(_arm(acs=acs, core=core), MODELS_ROOT, verdict=False)
    assert verdict.failed == failed, verdict.output
    assert (NAME in verdict.passed) is (not failed)
