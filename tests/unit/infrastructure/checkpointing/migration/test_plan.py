"""``multi_stage_note``: the converter's note follows the strategy class a run resolved to."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectramr.infrastructure.checkpointing.migration.plan import multi_stage_note

_MULTI = "spectramr.infrastructure.training.strategies.pipeline_strategy.MultiTrainingStrategy"


def _run(tmp_path: Path, training: dict) -> Path:
    (tmp_path / "resolved_config.json").write_text(json.dumps({"training": training}))
    return tmp_path


@pytest.mark.parametrize("training", [{"training_mode": "multi"}, {"strategy_class": _MULTI}])
def test_a_multi_stage_run_gets_the_note(tmp_path: Path, training: dict) -> None:
    assert "#2962" in multi_stage_note(_run(tmp_path, training))


def test_a_single_stage_run_gets_none(tmp_path: Path) -> None:
    assert multi_stage_note(_run(tmp_path, {"training_mode": "reconstruction"})) is None


def test_a_retired_strategy_name_gets_none(tmp_path: Path) -> None:
    assert multi_stage_note(_run(tmp_path, {"training_mode": "no_such_strategy"})) is None


def test_a_run_without_a_resolved_config_gets_none(tmp_path: Path) -> None:
    assert multi_stage_note(tmp_path) is None
