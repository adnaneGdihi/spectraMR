"""The profile verb's helpers live in sibling modules of ``profile_cli``."""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import pytest

from spectramr.cli.profile_child import TIMEOUT_EXIT_CODE, _diagnose, _run_child
from spectramr.cli.profile_cli_parser import attach_subparsers
from spectramr.cli.profile_preflight_interval import INTERVAL_TARGETS, check_validation_interval


def test_run_child_tees_output_to_the_log(tmp_path) -> None:
    log = tmp_path / "child.log"
    code = _run_child([sys.executable, "-c", "print('hello')"], log, timeout_s=30)
    assert code == 0
    assert "hello" in log.read_text(encoding="utf-8")


def test_diagnose_is_silent_on_success_and_names_the_timeout(tmp_path) -> None:
    assert _diagnose(0, tmp_path / "log", 5) is None
    record = _diagnose(TIMEOUT_EXIT_CODE, tmp_path / "log", 5)
    assert record is not None
    assert record["signature"] == "profile_timeout"


def test_attach_subparsers_registers_profile_with_a_handler() -> None:
    parser = argparse.ArgumentParser()
    attach_subparsers(parser.add_subparsers())
    args = parser.parse_args(["profile", "--config", "arm.yaml"])
    assert callable(args.func)


def test_interval_check_refuses_a_gate_that_cannot_fire() -> None:
    settings = SimpleNamespace(
        training=SimpleNamespace(max_iterations=10),
        validation=SimpleNamespace(schedule=SimpleNamespace(interval_steps=100, on_epoch=False)),
    )
    assert "train" in INTERVAL_TARGETS
    with pytest.raises(ValueError, match="can NEVER fire"):
        check_validation_interval(settings=settings, target="train")
    check_validation_interval(settings=settings, target="sanity_check")
