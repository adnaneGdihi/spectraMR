"""Behaviour of the functions split out of ``resolved_config_artifact`` (rebuild and writer)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.resolved_config_rebuild import (
    regrade_artifact,
    settings_from_resolved_config,
)
from spectramr.infrastructure.validation.resolved_config_writer import (
    FAILURE_SENTINEL_NAME,
    write_ledger_failure_sentinel,
)


def test_regrade_refuses_an_unnamed_checkpoint():
    with pytest.raises(ValueError, match="explicit checkpoint path"):
        regrade_artifact("auto")


def test_regrade_refuses_a_run_without_a_frozen_config(tmp_path):
    with pytest.raises(FileNotFoundError, match="left no frozen config"):
        regrade_artifact(tmp_path / "best.ckpt")


def test_settings_from_an_artifact_without_declared_block_raises(tmp_path):
    artifact = tmp_path / "resolved_config.json"
    artifact.write_text(json.dumps({"run": {}}))
    with pytest.raises(ValueError, match="no '_declared' block"):
        settings_from_resolved_config(artifact)


_ROOT = "databases/m4raw"


def _artifact_from_another_cwd(tmp_path, monkeypatch):
    """A run trained in ``train_cwd`` with a relative root; the cwd then moves to one holding a
    decoy tree at the same relative path, as an inference job launched elsewhere would."""
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        build_resolved_config_payload,
    )
    from tests.unit.data.plane_spec._settings import make_settings

    monkeypatch.delenv("SPECTRAMR_ROOT", raising=False)
    monkeypatch.delenv("SPECTRAMR_LEGACY_CLUSTER_PREFIX", raising=False)
    for cwd, content in (("train_cwd", b"trained-on"), ("infer_cwd", b"decoy")):
        (tmp_path / cwd / _ROOT).mkdir(parents=True)
        (tmp_path / cwd / _ROOT / "a.h5").write_bytes(content)
    monkeypatch.chdir(tmp_path / "train_cwd")
    settings = make_settings(data__source__root=_ROOT)
    artifact = tmp_path / "run" / "resolved_config.json"
    artifact.parent.mkdir()
    payload = build_resolved_config_payload(settings)
    artifact.write_text(json.dumps(payload))
    monkeypatch.chdir(tmp_path / "infer_cwd")
    return settings, artifact, payload


def test_an_artifact_rebuilt_from_another_cwd_opens_the_files_the_run_read(tmp_path, monkeypatch):
    settings, artifact, payload = _artifact_from_another_cwd(tmp_path, monkeypatch)
    rebuilt = settings_from_resolved_config(artifact)
    assert rebuilt.data.source.root == settings.data.source.root
    assert (Path(rebuilt.data.source.root) / "a.h5").read_bytes() == b"trained-on"
    assert payload["_declared"]["data"]["source"]["root"] == str(settings.data.source.root)
    assert payload["_data_root"] == {
        "root": str(settings.data.source.root),
        "declared": _ROOT,
        "base": "cwd",
    }


def test_an_artifact_rebuilt_from_another_cwd_keeps_the_plan_digest(tmp_path, monkeypatch):
    from spectramr.data.plane_spec.spec import build_plane_spec

    settings, artifact, _ = _artifact_from_another_cwd(tmp_path, monkeypatch)
    rebuilt = settings_from_resolved_config(artifact)
    assert build_plane_spec(rebuilt).digest() == build_plane_spec(settings).digest()


def test_an_artifact_without_the_root_record_reads_and_hashes_its_resolved_root(
    tmp_path, monkeypatch
):
    from spectramr.data.plane_spec.spec import build_plane_spec

    settings, artifact, payload = _artifact_from_another_cwd(tmp_path, monkeypatch)
    del payload["_data_root"]
    artifact.write_text(json.dumps(payload))
    rebuilt = settings_from_resolved_config(artifact)
    assert rebuilt.data.source.root == settings.data.source.root
    assert build_plane_spec(rebuilt).digest() != build_plane_spec(settings).digest()


def test_plant_a_root_record_naming_another_root_raises(tmp_path, monkeypatch):
    _, artifact, payload = _artifact_from_another_cwd(tmp_path, monkeypatch)
    payload["_data_root"]["root"] = str(tmp_path / "infer_cwd" / _ROOT)
    artifact.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="_data_root"):
        settings_from_resolved_config(artifact)


def test_failure_sentinel_lands_in_the_directory(tmp_path):
    out = write_ledger_failure_sentinel(tmp_path, RuntimeError("boom"))
    assert out == tmp_path / FAILURE_SENTINEL_NAME
    assert json.loads(out.read_text())["error"] == "RuntimeError: boom"


def test_a_run_saved_with_a_training_batch_size_still_rebuilds(tmp_path, monkeypatch):
    """Runs before 2026-12-26 froze the inert copy; refusing it would make them impossible to grade."""
    settings, artifact, payload = _artifact_from_another_cwd(tmp_path, monkeypatch)
    payload["_declared"].setdefault("training", {})["batch_size"] = 16
    artifact.write_text(json.dumps(payload))
    rebuilt = settings_from_resolved_config(artifact)
    assert rebuilt.data.loader.batch_size == settings.data.loader.batch_size
