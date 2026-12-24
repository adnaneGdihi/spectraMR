"""How ``check_plan`` reads the kernel: only a located refutation fails, anything else is unverified.

``bend`` is stood in for, so these run without the toolchain; the real kernel's
refutations are checked in ``test_plan_bend.py``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts import plan_bend
from spectramr.infrastructure.validation.plan_facts.plan_bend import (
    BEND_ABSENT,
    MODELS_ROOT,
    PlanVerdict,
    WrongBendError,
    check_plan,
)
from spectramr.infrastructure.validation.plan_facts.plan_parts import PLAN_PARTS
from tests.unit.infrastructure.validation.plan_facts.plan_cases import PLANTED, UNSTATED
from tests.unit.infrastructure.validation.plan_facts.plan_cases import kspace as _clean

LOSSES, METRICS = "declared_losses_reach", "declared_metrics_measured"


def _fake_bend(monkeypatch, result) -> list[str]:
    """Stand ``bend`` in with ``result``: a ``(returncode, stdout)`` pair or an exception."""
    calls: list[str] = []

    def fake(args, **kwargs):
        calls.append((Path(kwargs["cwd"]) / "PLAN.bend").read_text())
        if isinstance(result, BaseException):
            raise result
        return subprocess.CompletedProcess(args, result[0], result[1], "")

    monkeypatch.setattr(plan_bend, "_bend_binary", lambda: "/nonexistent/bend")
    monkeypatch.setattr(plan_bend.subprocess, "run", fake)
    return calls


def test_a_timeout_leaves_every_intent_unverified_without_a_split(monkeypatch) -> None:
    calls = _fake_bend(monkeypatch, subprocess.TimeoutExpired("bend", 600))
    verdict = check_plan(_clean(), MODELS_ROOT)
    assert (verdict.proven, verdict.failed, verdict.passed) == (False, (), ())
    assert verdict.unverified == tuple(PLAN_PARTS) and "timed out" in verdict.prover_error
    assert len(calls) == 1


_STRUCTURAL = (
    "SOME PROOFS FAIL\nError:\n- message  : a declared constructor (unknown: MS.Chosen)\n"
    "Location:\n28>|     case MS.Chosen{+ns}:\n"
)
_FOREIGN_LOCATION = (
    "SOME PROOFS FAIL\nError:\n- expected : False{}\n- observed : True{}\nLocation: helper\n"
)


@pytest.mark.parametrize(
    "result",
    [(1, "lean: Executable not found"), (1, _STRUCTURAL), (1, _FOREIGN_LOCATION), (0, "")],
    ids=["lean_failure", "structural_error", "unknown_location", "silent_exit_0"],
)
def test_output_that_is_neither_proof_nor_refutation_is_unverified(monkeypatch, result) -> None:
    calls = _fake_bend(monkeypatch, result)
    verdict = check_plan(_clean(), MODELS_ROOT)
    assert (verdict.proven, verdict.failed, verdict.passed) == (False, (), ())
    assert verdict.unverified == tuple(PLAN_PARTS) and verdict.prover_error
    assert len(calls) == 1 + len(PLAN_PARTS)


def test_a_refutation_counts_only_for_the_intent_it_locates(monkeypatch) -> None:
    refuted = _FOREIGN_LOCATION.replace("helper", "declared_losses_reach")
    _fake_bend(monkeypatch, (1, refuted))
    verdict = check_plan(_clean(), MODELS_ROOT)
    assert verdict.failed == ("declared_losses_reach",)
    # The same text from a run that checked another intent locates nothing it checked.
    assert verdict.unverified == (
        "strategy_resolves_to_declared",
        "declared_metrics_measured",
        "noise_basis_matches_served_coils",
        "network_units_inverted_once_before_dc",
        "declared_dc_method_is_built_in_its_noise_basis",
        "declared_mask_family_is_built",
        "coil_maps_read_only_the_guaranteed_core",
        "output_domain_decided_by_declaration",
        "metric_transform_is_the_declared_one",
        "declared_attention_is_built",
        "declared_model_kwargs_reach_the_constructor",
    )


def test_a_missing_model_file_is_unverified_and_runs_no_bend(monkeypatch, tmp_path) -> None:
    calls = _fake_bend(monkeypatch, (0, "ALL PROOFS CHECK"))
    verdict = check_plan(_clean(), tmp_path)
    assert verdict.unverified == tuple(PLAN_PARTS) and "missing" in verdict.prover_error
    assert not verdict.proven and calls == []


def _refuting(intent: str) -> tuple[int, str]:
    return 1, _FOREIGN_LOCATION.replace("helper", intent)


@pytest.mark.parametrize(
    ("verdict", "status"),
    [
        (PlanVerdict((), (), ""), "proven"),
        (PlanVerdict((), (), "", passed=(LOSSES,)), "proven"),
        (PlanVerdict((), (LOSSES,), "", passed=(METRICS,)), "partial"),
        (PlanVerdict((), (), "", prover_error="bend exited 1"), "partial"),
        (PlanVerdict((), (LOSSES,), "", bend_absent=True), "partial"),
        (PlanVerdict((LOSSES,), (), ""), "failed"),
        (PlanVerdict((LOSSES,), (METRICS,), ""), "failed"),
    ],
    ids=[
        "no_intent",
        "all_pass",
        "one_unverified",
        "prover_error",
        "bend_absent",
        "one_failed",
        "failed_beats_unverified",
    ],
)
def test_the_arm_verdict_follows_article_5(verdict: PlanVerdict, status: str) -> None:
    assert verdict.status == status
    assert verdict.proven is (status == "proven")


def test_one_unverified_intent_makes_the_arm_partial_not_proven(monkeypatch) -> None:
    """The defect: a plan whose every checked theorem held read as proven past an unverified intent."""
    _fake_bend(monkeypatch, (0, "ALL PROOFS CHECK"))
    verdict = check_plan(UNSTATED[LOSSES](_clean()), MODELS_ROOT)
    assert verdict.unverified == (LOSSES,) and verdict.failed == () and not verdict.prover_error
    assert (verdict.status, verdict.proven) == ("partial", False)


def test_a_refuted_intent_beside_an_unverified_one_is_failed(monkeypatch) -> None:
    _fake_bend(monkeypatch, _refuting(METRICS))
    facts = PLANTED[METRICS](UNSTATED[LOSSES](_clean()))
    verdict = check_plan(facts, MODELS_ROOT)
    assert verdict.failed == (METRICS,) and LOSSES in verdict.unverified
    assert verdict.status == "failed"


def test_every_theorem_checked_and_held_is_proven(monkeypatch) -> None:
    _fake_bend(monkeypatch, (0, "ALL PROOFS CHECK"))
    verdict = check_plan(_clean(), MODELS_ROOT)
    assert (verdict.status, verdict.passed) == ("proven", tuple(PLAN_PARTS))


def test_bend_hidden_from_path_leaves_every_theorem_unverified(monkeypatch, tmp_path) -> None:
    """The real resolver, with ``bend`` neither on PATH nor under ``~/.bend``."""
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(plan_bend.subprocess, "run", lambda *a, **k: pytest.fail("bend ran"))
    assert plan_bend._bend_binary() is None
    verdict = check_plan(UNSTATED[LOSSES](_clean()), MODELS_ROOT)
    assert verdict.bend_absent and verdict.status == "partial" and verdict.prover_error is None
    assert verdict.unverified == tuple(PLAN_PARTS)
    # An intent the facts cannot state keeps its own reason; only the theorems read "bend not installed".
    assert verdict.reasons[LOSSES] != BEND_ABSENT
    assert {verdict.reasons[n] for n in PLAN_PARTS if n != LOSSES} == {BEND_ABSENT}


def _bend_on_path(monkeypatch, root: Path, script: str, where: str = "path") -> Path:
    """A real executable named ``bend``, on PATH or at the installer's location only."""
    binary = root / ("path/bend" if where == "path" else ".bend/bin/bend")
    binary.parent.mkdir(parents=True)
    binary.write_text(f"#!/bin/sh\n{script}\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(root / "path"))
    monkeypatch.setenv("HOME", str(root))
    return binary


_CARGO = "echo \"error: unrecognized subcommand 'version'\" >&2; exit 2"


@pytest.mark.parametrize("where", ["path", "installer"])
@pytest.mark.parametrize(
    ("script", "said"),
    [
        (_CARGO, "unrecognized subcommand"),
        ("echo bend-lang 0.2.38", "bend-lang 0.2.38"),
        ("echo bend 3.0.0", "bend 3.0.0"),
        ("echo bend 2.0.40; exit 1", "bend 2.0.40"),
        ("exit 0", "nothing"),
    ],
    ids=["cargo", "old_version", "other_major", "failed", "silent"],
)
def test_a_bend_that_is_not_bend_2_is_refused_by_name(
    monkeypatch, tmp_path, script: str, said: str, where: str
) -> None:
    binary = _bend_on_path(monkeypatch, tmp_path, script, where)
    with pytest.raises(WrongBendError) as err:
        check_plan(_clean(), MODELS_ROOT)
    assert str(binary) in str(err.value) and said in str(err.value)


def test_a_file_that_cannot_be_executed_is_refused_by_name(monkeypatch, tmp_path) -> None:
    binary = _bend_on_path(monkeypatch, tmp_path, "", "installer")
    binary.chmod(0o644)
    with pytest.raises(WrongBendError, match="PermissionError"):
        plan_bend._bend_binary()


def test_a_wrong_bend_on_path_is_not_passed_over_for_the_installed_one(
    monkeypatch, tmp_path
) -> None:
    _bend_on_path(monkeypatch, tmp_path, "echo bend 2.0.40", "installer")
    wrong = _bend_on_path(monkeypatch, tmp_path, _CARGO)
    with pytest.raises(WrongBendError, match=str(wrong)):
        plan_bend._bend_binary()


@pytest.mark.parametrize("where", ["path", "installer"])
def test_bend_2_is_accepted_and_asked_once(monkeypatch, tmp_path, where: str) -> None:
    log = tmp_path / "log"
    binary = _bend_on_path(monkeypatch, tmp_path, f"echo x >> {log}; echo bend 2.0.40", where)
    assert [plan_bend._bend_binary() for _ in range(3)] == [str(binary)] * 3
    assert log.read_text() == "x\n"
