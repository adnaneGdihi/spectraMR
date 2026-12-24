"""How the audit grades ``PLAN.bend``: refuted and undecided fail, unverified-by-design is INFO.

``check_plan`` and ``extract_facts`` are stood in for, so these run without the toolchain.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from spectramr.infrastructure.validation import strict_audit
from spectramr.infrastructure.validation.config_health_checker import HealthCheckReport
from spectramr.infrastructure.validation.plan_facts import plan_audit, plan_bend
from spectramr.infrastructure.validation.plan_facts.plan_bend import BEND_ABSENT, PlanVerdict
from spectramr.infrastructure.validation.witness.registry import Severity


def _stub(monkeypatch, verdict: PlanVerdict | Exception) -> None:
    import spectramr.infrastructure.validation.plan_facts as pf

    monkeypatch.setattr(pf, "extract_facts", lambda settings: object())

    def check(facts):
        if isinstance(verdict, Exception):
            raise verdict
        return verdict

    monkeypatch.setattr(plan_bend, "check_plan", check)


def _by_name(verdicts):
    return {v.witness_name: v for v in verdicts}


def test_proven_intents_pass(monkeypatch) -> None:
    _stub(monkeypatch, PlanVerdict(failed=(), unverified=(), output="", passed=("a", "b")))
    out = _by_name(plan_audit.plan_verdicts(object()))
    assert set(out) == {"plan.a", "plan.b"}
    assert all(v.passed for v in out.values())


def test_a_refuted_intent_is_an_error(monkeypatch) -> None:
    _stub(
        monkeypatch,
        PlanVerdict(failed=("a",), unverified=(), output="", passed=("b",), reasons={"a": "x"}),
    )
    out = _by_name(plan_audit.plan_verdicts(object()))
    assert not out["plan.a"].passed
    assert out["plan.a"].severity is Severity.ERROR
    assert "x" in out["plan.a"].message
    assert out["plan.b"].passed


def test_unverified_by_design_is_info_not_a_pass(monkeypatch) -> None:
    _stub(
        monkeypatch,
        PlanVerdict(failed=(), unverified=("a",), output="", reasons={"a": "no declaration"}),
    )
    (v,) = plan_audit.plan_verdicts(object())
    assert (v.witness_name, v.passed, v.severity) == ("plan.a", False, Severity.INFO)


def test_unread_facts_are_an_error_not_info(monkeypatch) -> None:
    _stub(
        monkeypatch,
        PlanVerdict(failed=(), unverified=("a",), output="", reasons={"a": "boom"}, unread=("a",)),
    )
    (v,) = plan_audit.plan_verdicts(object())
    assert (v.witness_name, v.passed, v.severity) == ("plan.a", False, Severity.ERROR)


def test_check_plan_names_the_unread_intents(monkeypatch) -> None:
    from spectramr.infrastructure.validation.plan_facts.plan_parts import Unverified

    monkeypatch.setattr(plan_bend, "_bend_binary", lambda: None)
    monkeypatch.setattr(
        plan_bend,
        "render_parts",
        lambda facts: [(None, Unverified("a", "x", unread=True)), (None, Unverified("b", "y"))],
    )
    verdict = plan_bend.check_plan(object())
    assert verdict.unread == ("a",)


@pytest.mark.parametrize(
    "verdict",
    [
        PlanVerdict(failed=(), unverified=("a",), output="", bend_absent=True),
        PlanVerdict(failed=(), unverified=("a",), output="", prover_error="timed out"),
        RuntimeError("facts"),
    ],
    ids=["bend-absent", "prover-error", "facts-raise"],
)
def test_an_undecided_plan_is_an_error(monkeypatch, verdict) -> None:
    if isinstance(verdict, RuntimeError):
        import spectramr.infrastructure.validation.plan_facts as pf

        monkeypatch.setattr(pf, "extract_facts", lambda s: (_ for _ in ()).throw(verdict))
    else:
        _stub(monkeypatch, verdict)
    out = plan_audit.plan_verdicts(object())
    errors = [v for v in out if not v.passed and v.severity is Severity.ERROR]
    assert errors and errors[0].witness_name == "plan.undecided"
    if isinstance(verdict, PlanVerdict) and verdict.bend_absent:
        assert BEND_ABSENT in errors[0].message


def test_a_bend_that_is_not_bend_2_is_an_error_naming_the_binary(monkeypatch) -> None:
    def refuse():
        raise plan_bend.WrongBendError("/cargo/bin/bend is not Bend 2")

    monkeypatch.setattr(plan_bend, "_bend_binary", refuse)
    monkeypatch.setattr("spectramr.infrastructure.validation.plan_facts.extract_facts", lambda s: s)
    (v,) = plan_audit.plan_verdicts(object())
    assert (v.witness_name, v.passed, v.severity) == ("plan.undecided", False, Severity.ERROR)
    assert "/cargo/bin/bend is not Bend 2" in v.message


def test_the_audit_report_carries_the_plan(monkeypatch) -> None:
    from spectramr.infrastructure.validation.witness import gate

    monkeypatch.setattr(gate, "run_witnesses", lambda subject, tiers: [])
    monkeypatch.setattr(
        "spectramr.infrastructure.validation.witness.run_witnesses",
        lambda subject, tiers: [],
    )
    _stub(monkeypatch, PlanVerdict(failed=("a",), unverified=(), output=""))
    monkeypatch.setattr(
        "spectramr.infrastructure.validation.witness.WitnessSubject.for_audit",
        classmethod(lambda cls, **kw: type("S", (), {"raw_config": {}})()),
    )
    report: HealthCheckReport = strict_audit.audit_report(None, object())
    assert [r.check_name for r in report.errors] == ["plan.a"]
    assert strict_audit.audit_exit_code(report, strict=True) == 2


# --- Planted violations through the real kernel: each shape a retired check refused. ---

_ARM = (
    Path(__file__).resolve().parents[5]
    / "experiments/inprogress/self_supervised/ssdu_m4raw_r4.yaml"
)
_HAVE_BEND = shutil.which("bend") or (Path.home() / ".bend" / "bin" / "bend").is_file()
_SSDU = "spectramr.infrastructure.training.strategies.ssdu_strategy"
_STRATEGY = "plan.strategy_resolves_to_declared"
_TRANSFORM = "plan.metric_transform_is_the_declared_one"


def _training(strategy_class: str | None, training_mode: str | None = None):
    def edit(raw: dict) -> None:
        raw["training"].pop("strategy_class", None)
        raw["training"].pop("training_mode", None)
        if strategy_class is not None:
            raw["training"]["strategy_class"] = strategy_class
        if training_mode is not None:
            raw["training"]["training_mode"] = training_mode

    return edit


def _transform(raw: dict) -> None:
    raw.setdefault("metrics", {})["transform"] = "magnitude"


_PLANTS = {
    # check_strategy_class_resolves / check_strategy_registry: bare unknown token.
    "bare-unknown-strategy": (_training("nonexistent_strategy_xyzzy_999"), _STRATEGY),
    # check_strategy_registry: the module imports, the class does not exist.
    "missing-class": (_training(f"{_SSDU}.NoSuchStrategy"), _STRATEGY),
    # check_strategy_registry: the module does not import.
    "missing-module": (_training("spectramr.no_such_module.NoSuchStrategy"), _STRATEGY),
    # check_strategy_registry: a training_mode the table does not hold.
    "unknown-training-mode": (_training(None, "no_such_mode_xyzzy"), _STRATEGY),
    # check_strategy_registry: neither strategy_class nor training_mode is declared.
    "no-strategy-declared": (_training(None, None), _STRATEGY),
    # metric_transform_declared_once: metrics.transform disagrees with the scored one.
    "transform-disagrees": (_transform, _TRANSFORM),
}


def _settings(tmp_path: Path, edit=None):
    from spectramr.config.settings import TrainingSettings

    raw = yaml.safe_load(_ARM.read_text())
    if edit is not None:
        edit(raw)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(str(path))


_formal = pytest.mark.formal
_needs_bend = pytest.mark.skipif(not _HAVE_BEND, reason="bend is not installed")


@_formal
@_needs_bend
def test_the_clean_arm_has_no_plan_error(tmp_path) -> None:
    out = plan_audit.plan_verdicts(_settings(tmp_path))
    assert [v.witness_name for v in out if not v.passed and v.severity is Severity.ERROR] == []
    assert _by_name(out)[_STRATEGY].passed


@_formal
@_needs_bend
@pytest.mark.parametrize("plant", sorted(_PLANTS))
def test_a_planted_violation_turns_its_intent_red(tmp_path, plant) -> None:
    edit, intent = _PLANTS[plant]
    out = _by_name(plan_audit.plan_verdicts(_settings(tmp_path, edit)))
    assert intent in out, sorted(out)
    assert not out[intent].passed
    assert out[intent].severity is Severity.ERROR
