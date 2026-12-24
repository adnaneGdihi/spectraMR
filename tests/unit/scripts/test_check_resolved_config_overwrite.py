"""Planted trees for ``scripts/diagnostics/check_resolved_config_overwrite.py``.

Each tree is written with the writer's own filenames, so a rename in the writer breaks
these tests rather than silently making the checker look at nothing.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.resolved_config_artifact import (
    RESOLVED_CONFIG_NAME,
    resolved_config_run_name,
)

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "diagnostics" / "check_resolved_config_overwrite.py"


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("check_resolved_config_overwrite", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_resolved_config_overwrite"] = mod
    spec.loader.exec_module(mod)
    return mod


def _payload(run_id: str, batch_size: int) -> dict:
    return {
        "data": {"loader": {"batch_size": batch_size}},
        "_ledger": {"run_id": run_id, "source": "run_training_pipeline"},
    }


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _clean_run(root: Path) -> Path:
    run = root / "clean_arm" / "run_A"
    _write(run / RESOLVED_CONFIG_NAME, _payload("A", 3))
    _write(run / resolved_config_run_name("A"), _payload("A", 3))
    return run


def _overwritten_run(root: Path) -> Path:
    """Trained as run B, then a re-grade (run C) replaced the canonical record."""
    run = root / "over_arm" / "run_B"
    _write(run / RESOLVED_CONFIG_NAME, _payload("C", 5))
    _write(run / resolved_config_run_name("B"), _payload("B", 3))
    _write(run / resolved_config_run_name("C"), _payload("C", 5))
    return run


def test_clean_tree_reports_no_mismatch(checker, tmp_path, capsys) -> None:
    _clean_run(tmp_path)
    assert checker.main([str(tmp_path)]) == 0
    assert "clean=1" in capsys.readouterr().out


def test_overwritten_canonical_record_is_reported(checker, tmp_path, capsys) -> None:
    run = _overwritten_run(tmp_path)
    assert checker.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert str(run) in out
    assert "overwritten" in out
    verdict = checker.check_run(run)
    assert verdict["status"] == "overwritten"
    assert verdict["canonical_run_id"] == "C"
    # The B copy is the one that disagrees; the C copy is the regrade's own record.
    assert set(verdict["differing_copies"]) == {"B"}
    assert verdict["differing_copies"]["B"] == ["_ledger", "data"]


def test_legacy_run_without_a_copy_is_not_a_mismatch(checker, tmp_path) -> None:
    run = tmp_path / "legacy" / "run_L"
    _write(run / RESOLVED_CONFIG_NAME, _payload("L", 3))
    assert checker.check_run(run)["status"] == "no_copy"
    assert checker.main([str(tmp_path)]) == 0


def test_copy_without_canonical_record_is_reported(checker, tmp_path) -> None:
    run = tmp_path / "orphan" / "run_O"
    _write(run / resolved_config_run_name("O"), _payload("O", 3))
    assert checker.check_run(run)["status"] == "canonical_missing"
    assert checker.main([str(tmp_path)]) == 1


def test_unreadable_canonical_record_is_reported(checker, tmp_path) -> None:
    run = tmp_path / "broken" / "run_X"
    run.mkdir(parents=True)
    (run / RESOLVED_CONFIG_NAME).write_text("{not json")
    assert checker.check_run(run)["status"] == "unreadable"
    assert checker.main([str(tmp_path)]) == 1


def test_mixed_tree_counts_each_status(checker, tmp_path, capsys) -> None:
    _clean_run(tmp_path)
    _overwritten_run(tmp_path)
    assert checker.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out == "runs=2 clean=1 overwritten=1"


def test_missing_root_is_a_usage_error(checker, tmp_path) -> None:
    assert checker.main([str(tmp_path / "nope")]) == 2
