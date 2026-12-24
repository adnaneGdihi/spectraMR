"""The shared verdict shape for "a declared knob has a reader"."""

from __future__ import annotations

from spectramr.infrastructure.validation.witness.checks.declared_readout import (
    declared_readout_verdict,
    reader_defect,
)
from spectramr.infrastructure.validation.witness.registry import Severity, Stage, Tier


def test_a_defect_is_an_error_naming_its_keys() -> None:
    v = declared_readout_verdict(
        "w",
        category="dead_knob",
        defect="unread",
        message="ok",
        yaml_keys=("a.b",),
        class_ids=("c",),
    )
    assert (v.passed, v.severity, v.message, v.yaml_keys) == (
        False,
        Severity.ERROR,
        "unread",
        ("a.b",),
    )
    assert (v.stage, v.tier, v.category, v.class_ids) == (
        Stage.DECLARE,
        Tier.T1,
        "dead_knob",
        ("c",),
    )


def test_no_defect_is_an_info_pass_without_keys() -> None:
    v = declared_readout_verdict(
        "w", category="dead_knob", defect=None, message="ok", yaml_keys=("a",)
    )
    assert (v.passed, v.severity, v.message, v.yaml_keys) == (True, Severity.INFO, "ok", ())


def test_reader_defect_reports_an_unresolved_strategy_without_asking_it() -> None:
    def _unreached(_cls: type) -> str:
        raise AssertionError("asked an unresolved strategy")

    assert reader_defect(None, _unreached) == "the training strategy could not be resolved"
    assert (
        reader_defect(int, lambda cls: f"{cls.__name__} does not read it") == "int does not read it"
    )
    assert reader_defect(int, lambda _cls: None) is None
