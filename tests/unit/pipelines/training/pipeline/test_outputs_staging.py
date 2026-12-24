"""The end of a run, however it ends, stops the background copies and stamps what they did."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.data import staging
from spectramr.pipelines.training.pipeline import outputs, run

DONE = {"copied": 3, "bytes_copied": 12, "seconds": 0.5}


def _state(tmp_path: Path, provenance: dict | None) -> SimpleNamespace:
    files = [tmp_path / "provenance.json", tmp_path / "provenance_run_x.json"]
    return SimpleNamespace(provenance=provenance, provenance_files=files)


def test_the_final_record_replaces_the_one_from_the_start(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(staging, "close_background", lambda: DONE)
    state = _state(tmp_path, {"run_id": "x", "data_staging": {"background": {"copied": 0}}})
    outputs.close_staging(state)
    for path in state.provenance_files:
        stamp = json.loads(path.read_text())
        assert stamp["data_staging"]["background"] == DONE and stamp["run_id"] == "x"


@pytest.mark.parametrize("done, provenance", [(None, {"data_staging": {}}), (DONE, None)])
def test_nothing_is_written_without_copies_or_a_provenance(
    tmp_path: Path, monkeypatch, done, provenance
) -> None:
    monkeypatch.setattr(staging, "close_background", lambda: done)
    outputs.close_staging(_state(tmp_path, provenance))
    assert list(tmp_path.iterdir()) == []


def test_a_run_that_raises_still_stops_the_copies(monkeypatch) -> None:
    closed = []

    def refuse(_run) -> None:
        raise RuntimeError("refused")

    monkeypatch.setattr(run, "admit_run", refuse)
    monkeypatch.setattr(run, "close_staging", closed.append)
    with pytest.raises(RuntimeError, match="refused"):
        run.run_training_pipeline(config=SimpleNamespace())
    assert len(closed) == 1
