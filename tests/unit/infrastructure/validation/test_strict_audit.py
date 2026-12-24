"""``train`` refuses what ``audit --strict`` rejects, for an arm that opts in.

One report builder and one verdict rule serve both surfaces; these tests pin the rule,
the opt-in, the knob's validation and stamp, and that ``train`` consults the gate before
it builds anything.
"""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.audit import AuditConfigSchema
from spectramr.infrastructure.logging import provenance as prov
from spectramr.infrastructure.validation import strict_audit as sa
from spectramr.infrastructure.validation.config_health_checker import (
    HealthCheckReport,
    HealthCheckResult,
)


def _report(*severities: str) -> HealthCheckReport:
    return HealthCheckReport(
        results=[
            HealthCheckResult(False, f"check_{i}", f"finding {i}", s)
            for i, s in enumerate(severities)
        ]
    )


@pytest.mark.parametrize(
    ("severities", "strict", "probe_failed", "code"),
    [
        ((), True, False, 0),
        (("warning",), False, False, 1),
        (("warning",), True, False, 2),
        (("error",), False, False, 2),
        ((), False, True, 2),
    ],
)
def test_audit_exit_code(severities, strict, probe_failed, code) -> None:
    assert (
        sa.audit_exit_code(_report(*severities), strict=strict, probe_failed=probe_failed) == code
    )


def _config(enforce: bool | None) -> SimpleNamespace:
    audit = None if enforce is None else SimpleNamespace(enforce_at_train=enforce)
    return SimpleNamespace(audit=audit)


@pytest.mark.parametrize("enforce", [None, False])
def test_an_arm_that_has_not_opted_in_is_never_refused(enforce, monkeypatch) -> None:
    monkeypatch.setattr(sa, "audit_report", lambda path, config, **_: _report("error"))
    assert sa.strict_audit_refusal(_config(enforce)) is None


def test_a_clean_report_lets_an_opted_in_arm_run(monkeypatch) -> None:
    monkeypatch.setattr(sa, "audit_report", lambda path, config, **_: _report())
    assert sa.strict_audit_refusal(_config(True)) is None


@pytest.mark.parametrize("severity", ["warning", "error"])
def test_an_opted_in_arm_is_refused_on_any_finding(severity, monkeypatch) -> None:
    """A warning alone refuses: the gate is the strict verdict, not the fatal subset."""
    monkeypatch.setattr(sa, "audit_report", lambda path, config, **_: _report(severity))
    refusal = sa.strict_audit_refusal(_config(True))
    assert refusal is not None and "check_0: finding 0" in refusal


def test_the_knob_is_validated() -> None:
    assert AuditConfigSchema(enforce_at_train=True).enforce_at_train is True
    assert AuditConfigSchema().enforce_at_train is False
    with pytest.raises(ValidationError):
        AuditConfigSchema(enforce_at_trian=True)


def test_the_knob_is_stamped_into_provenance() -> None:
    config = SimpleNamespace(
        data=SimpleNamespace(batch_size=1),
        optimization=SimpleNamespace(gradient_accumulation_steps=1),
        model=SimpleNamespace(model_type="unet"),
        training=SimpleNamespace(strategy_class=None, training_mode="reconstruction"),
        audit=SimpleNamespace(enforce_at_train=True),
        model_dump=lambda mode="json": {"a": 1},
    )
    assert prov.collect_run_provenance(config, seed=1, device="cpu", run_name="r")[
        "strict_audit_gate"
    ]


def test_train_consults_the_gate_before_building_the_container() -> None:
    """The gate sits in the seeding stage, which the run pipeline runs before bootstrap builds."""
    from spectramr.pipelines.training.pipeline import bootstrap_phase, run, seeding

    def first_call_line(module, name):
        calls = (
            n.lineno
            for n in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(n, ast.Call)
            and getattr(n.func, "attr", getattr(n.func, "id", None)) == name
        )
        return min(calls, default=None)

    gate = first_call_line(seeding, "strict_audit_refusal")
    build = first_call_line(bootstrap_phase, "build_container")
    assert gate is not None, "the seeding stage no longer calls strict_audit_refusal"
    assert build is not None, "bootstrap no longer builds the container"
    stage_gate = first_call_line(run, "seed_and_check_health")
    stage_build = first_call_line(run, "bootstrap_run")
    assert stage_gate is not None and stage_build is not None and stage_gate < stage_build, (
        "the strict-audit gate must run before the container is built"
    )
