"""SPEC-LIFECYCLE-001 X4: ``adapt_stage_declares_parent``, one test per planted violation shape."""

from __future__ import annotations

import subprocess
import sys

import pytest

from spectramr.infrastructure.training.lifecycle_stage import declares_parent
from spectramr.infrastructure.validation.witness.checks.adapt_parent_checks import (
    adapt_stage_declares_parent,
)
from spectramr.infrastructure.validation.witness.subject import WitnessSubject

ADAPT_KEYS = ("domain_adaptation", "ttt", "spectra_tta", "test_time_optimization")


def _run(strategy: str, model: dict | None = None):
    cfg = {"training": {"strategy_class": strategy}, "model": model or {}}
    return adapt_stage_declares_parent(WitnessSubject.for_ci(None, cfg))


@pytest.mark.parametrize("key", ADAPT_KEYS)
def test_plant_adapt_arm_without_a_parent_fails_naming_the_field(key) -> None:
    (verdict,) = _run(key)
    assert not verdict.passed
    assert verdict.yaml_keys == ("model.checkpoint_path",)
    assert "checkpoint_from" in verdict.fix_hint


@pytest.mark.parametrize("key", ADAPT_KEYS)
def test_adapt_arm_with_model_checkpoint_path_passes(key) -> None:
    assert _run(key, {"checkpoint_path": "runs/parent/ckpt"}) == []


def test_plant_blank_checkpoint_path_is_not_a_parent() -> None:
    assert len(_run("ttt", {"checkpoint_path": "  "})) == 1


def test_parent_via_campaign_checkpoint_from_is_a_declared_parent() -> None:
    cfg = {"model": {}}
    assert not declares_parent(cfg)
    assert declares_parent(cfg, checkpoint_from={"stage": "a", "experiment": "b"})


def test_a_parent_on_a_train_arm_is_not_subject() -> None:
    assert _run("reconstruction", {"checkpoint_path": "runs/parent/ckpt"}) == []


def test_a_non_adapt_arm_without_a_parent_is_not_subject() -> None:
    assert _run("reconstruction") == []


def test_an_arm_naming_no_strategy_is_not_subject() -> None:
    assert adapt_stage_declares_parent(WitnessSubject.for_ci(None, {"model": {}})) == []


def test_reachable_from_a_cold_import_of_the_witness_package() -> None:
    code = (
        "from spectramr.infrastructure.validation.witness import get_witness_registry as g;"
        "print(g().get('adapt_stage_declares_parent') is not None)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"
