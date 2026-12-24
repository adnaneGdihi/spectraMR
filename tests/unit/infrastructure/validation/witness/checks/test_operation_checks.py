"""SPEC-LIFECYCLE-001 X3: ``operation_declaration_resolves`` turns red on each way an operation YAML can be wrong."""

import pytest

from spectramr.infrastructure.validation.witness.checks import operation_checks as oc
from spectramr.infrastructure.validation.witness.gate import scheduled_witnesses
from spectramr.infrastructure.validation.witness.registry import Tier, get_witness_registry
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

GOOD = {"operation": "ema_select", "sources": ["a.pt"], "block": {"selection": {"metric": "psnr"}}}


def test_a_valid_declaration_is_clean():
    assert oc.operation_declaration_findings(GOOD) == []


@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ({**GOOD, "operation": "no_such_operation"}, "unknown checkpoint operation"),
        ({**GOOD, "block": {}}, "block of 'ema_select'"),
        ({**GOOD, "block": {"selection": {"metric": "psnr", "bogus": 1}}}, "block of 'ema_select'"),
        ({**GOOD, "sources": []}, "does not validate"),
        ({**GOOD, "lr": 1}, "does not validate"),
    ],
)
def test_each_planted_declaration_error_is_reported(raw, needle):
    findings = oc.operation_declaration_findings(raw)
    assert len(findings) == 1 and needle in findings[0]


def test_the_witness_is_scheduled_on_an_operation_yaml_and_not_on_a_training_arm():
    subject = WitnessSubject.for_ci(None, GOOD)
    names = {w.name for w in scheduled_witnesses(subject, tiers=frozenset(Tier))}
    assert oc.WITNESS_NAME in names
    arm = WitnessSubject.for_ci(None, {"training": {"training_mode": "ssdu"}})
    assert oc.WITNESS_NAME not in {w.name for w in scheduled_witnesses(arm, tiers=frozenset(Tier))}


def test_the_witness_returns_a_failing_verdict_for_a_bad_declaration():
    fn = get_witness_registry().get(oc.WITNESS_NAME).fn
    verdicts = fn(WitnessSubject.for_ci(None, {**GOOD, "operation": "nope"}))
    assert [v.passed for v in verdicts] == [False]
