"""Planted arms for ``scripts/ci/check_scheduler_specs_resolve.py``.

An unresolvable schedule turns the gate red; a resolvable one, an unparseable file and an
arm under ``archive/`` leave it green -- the last two are skipped, never graded.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tests.utils.repo_scripts import require_repo_file

_SCRIPT = require_repo_file("scripts/ci/check_scheduler_specs_resolve.py")


def _load_script():
    spec = importlib.util.spec_from_file_location("_scheduler_resolve_gate", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _load_script()

#: The live failure shape: a cosine schedule with no T_max and no training horizon.
_UNRESOLVABLE = "optimization:\n  lr_scheduler_strategy: cosine\n"
_RESOLVABLE = "optimization:\n  lr_scheduler_strategy: cosine\ntraining:\n  max_iterations: 100\n"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "SCHEDULER_RESOLVE_BASELINE", tmp_path / "baseline.txt")
    return tmp_path


def _arm(root: Path, rel: str, text: str) -> None:
    path = root / "experiments" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_an_unresolvable_schedule_fails_the_gate(sandbox, capsys) -> None:
    _arm(sandbox, "planted.yaml", _UNRESOLVABLE)
    assert gate.main(["gate", "experiments"]) == 1
    assert "experiments/planted.yaml" in capsys.readouterr().out


def test_a_resolvable_schedule_passes_the_gate(sandbox) -> None:
    _arm(sandbox, "clean.yaml", _RESOLVABLE)
    assert gate.main(["gate", "experiments"]) == 0


def test_unparseable_and_archived_arms_are_skipped_not_graded(sandbox, capsys) -> None:
    _arm(sandbox, "broken.yaml", "optimization: [1, 2\n")
    _arm(sandbox, "archive/old.yaml", _UNRESOLVABLE)
    _arm(sandbox, "clean.yaml", _RESOLVABLE)
    assert gate.main(["gate", "experiments"]) == 0
    assert "checked 1 configs" in capsys.readouterr().out


_SCHEMA_INVALID = "optimization:\n  lr_scheduler_strategy: cosine\n  no_such_knob: 1\n"


def test_an_ungraded_baseline_entry_is_not_called_resolved(sandbox, capsys) -> None:
    _arm(sandbox, "invalid.yaml", _SCHEMA_INVALID)
    gate.SCHEDULER_RESOLVE_BASELINE.write_text("experiments/invalid.yaml\n")
    assert gate.main(["gate", "experiments"]) == 0
    out = capsys.readouterr().out
    assert "1 baseline entr(ies) not graded" in out
    assert "now resolve" not in out


def test_an_update_keeps_ungraded_entries_and_drops_fixed_ones(sandbox) -> None:
    _arm(sandbox, "invalid.yaml", _SCHEMA_INVALID)
    _arm(sandbox, "fixed.yaml", _RESOLVABLE)
    gate.SCHEDULER_RESOLVE_BASELINE.write_text("experiments/invalid.yaml\nexperiments/fixed.yaml\n")
    assert gate.main(["gate", "experiments", "--update-baseline"]) == 0
    assert gate.read_baseline() == {"experiments/invalid.yaml"}


@pytest.mark.parametrize(
    "text",
    [
        # An epoch-bounded run: max_iterations -1 is not a horizon.
        _UNRESOLVABLE + "training:\n  max_iterations: -1\n  epochs: 20\n",
        # A scheduler block with no family resolves to the cosine default.
        "optimization:\n  scheduler:\n    warmup_steps: 10\n",
        # Epochs alone are not a horizon either.
        _UNRESOLVABLE + "training:\n  epochs: 100\n",
    ],
    ids=["max_iterations_minus_one", "family_defaulted", "epochs_only"],
)
def test_every_live_shape_of_a_missing_horizon_fails_the_gate(sandbox, text) -> None:
    _arm(sandbox, "planted.yaml", text)
    assert gate.main(["gate", "experiments"]) == 1


def test_a_declared_t_max_passes_without_a_training_horizon(sandbox) -> None:
    _arm(sandbox, "clean.yaml", "optimization:\n  lr_scheduler_strategy: cosine\n  T_max: 50\n")
    assert gate.main(["gate", "experiments"]) == 0
