"""The determinism migrator edits one scalar by position and states what it cannot rewrite."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "migrations"
    / "migrate_determinism_to_enum.py"
)
_spec = importlib.util.spec_from_file_location("migrate_determinism_to_enum", _PATH)
mig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mig)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("  deterministic: true", "  deterministic: warn"),
        ("  deterministic: false  # off: autotuner", '  deterministic: "off"  # off: autotuner'),
        ("  deterministic: True", "  deterministic: warn"),
    ],
)
def test_rewrites_one_scalar_and_keeps_the_comment(line, expected) -> None:
    text = f"model: {{}}\ntraining:\n  seed_note: 'deterministic: true'\n{line}\n  x: 1\n"
    new, olds, bad = mig.rewrite(text)
    assert new == text.replace(line, expected) and len(olds) == 1 and not bad


def test_flow_form_and_second_document() -> None:
    text = "training: {deterministic: false, x: 1}\n---\ntraining:\n  deterministic: true\n"
    new, olds, bad = mig.rewrite(text)
    assert olds == [False, True] and not bad
    assert [d["training"]["deterministic"] for d in yaml.safe_load_all(new)] == ["off", "warn"]


def test_enum_values_are_left_and_odd_values_are_reported() -> None:
    assert mig.rewrite("training:\n  deterministic: strict\n")[1:] == ([], [])
    new, olds, bad = mig.rewrite("training:\n  deterministic: 'true'\n")
    assert new.endswith("'true'\n") and olds == [] and len(bad) == 1
    assert mig.rewrite("other:\n  deterministic: true\n")[1] == []
