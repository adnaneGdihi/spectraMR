"""The MLflow sync keeps each run's steps, skips unchanged runs and feeds the hub's links."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlflow")
from spectramr.infrastructure.reporting.hub import build_hub
from spectramr.infrastructure.reporting.hub.mlflow_sync import IDS, fingerprint, sync
from tests.utils.png_fixture import write_png


@pytest.fixture
def tree(campaigns: Path) -> Path:
    # The fixture writes placeholder bytes; the sync opens the strips as real PNGs.
    for png in campaigns.rglob("logs/metrics/*_images/*.png"):
        write_png(png, np.zeros((8, 8), np.uint8))
    return campaigns


def _client(out: Path):  # type: ignore[no-untyped-def]
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=json.loads((out / IDS).read_text())["tracking_uri"])


def test_sync_logs_steps_params_tests_and_images(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    res = sync(tree / "camp_a", out)
    assert res["synced"] == 3 and res["images"] == 6
    client = _client(out)
    exp_id, rid = res["runs"]["arm_r4"]
    history = client.get_metric_history(rid, "train/loss")
    assert [(m.step, m.value) for m in history] == [(1, 1.0), (2, 0.5)]
    run = client.get_run(rid)
    assert run.data.metrics["test/inference/psnr"] == 30.0  # one campaign: no nested mirror
    assert run.data.params["hub.R"] == "4.0"
    assert run.data.tags["hub.campaign"] == "camp_a"
    exp = client.get_experiment(exp_id)
    assert exp.name == "hub/camp_a"
    # Without this tag MLflow 3 opens the experiment in its GenAI (tracing) views.
    assert exp.tags["mlflow.experimentKind"] == "custom_model_development"
    assert (out / "mlflow.db").exists()


def test_second_sync_is_a_no_op_until_files_change(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    sync(tree / "camp_a", out)
    again = sync(tree / "camp_a", out)
    assert (again["synced"], again["unchanged"]) == (0, 3)
    summary = tree / "camp_a" / "arm_r8" / "run_summary.json"
    os.utime(summary, (summary.stat().st_atime, summary.stat().st_mtime + 10))
    third = sync(tree / "camp_a", out)
    assert (third["synced"], third["unchanged"]) == (1, 2)


def test_fingerprint_tracks_inference_files(tree: Path) -> None:
    run = tree / "camp_a" / "arm_r4"
    before = fingerprint(run)
    (run / "inference" / "test_metrics.json").write_text('{"metrics": {"val_psnr": 1}}')
    os.utime(run / "inference" / "test_metrics.json", (1, 1))
    assert fingerprint(run) != before


def test_hub_links_runs_after_a_sync(tree: Path, tmp_path: Path) -> None:
    out = tmp_path / "hub"
    sync(tree / "camp_a", out)
    build_hub(tree / "camp_a", out, run_pages=False)
    text = (out / "_hub_data" / "index.js").read_text()
    index = json.loads(text[len("window.XINDEX=") : -1])
    assert index["mlflow"]["runs"]["arm_r4"][1]
    core = (out / "_assets" / "hub_core.js").read_text()
    assert "workflowType=machine_learning" in core  # links open MLflow's model-training views
    assert "mlflow ui --backend-store-uri" in (out / "reports.html").read_text()


def test_resync_tags_an_experiment_made_before_the_kind_tag(tree: Path, tmp_path: Path) -> None:
    from mlflow.tracking import MlflowClient

    from spectramr.infrastructure.reporting.hub.mlflow_sync import default_uri

    out = tmp_path / "hub"
    out.mkdir()
    # An explicit artifact location: the default is ./mlruns under the working directory.
    old = MlflowClient(default_uri(out)).create_experiment(
        "hub/camp_a", artifact_location=(out / "old_artifacts").as_uri()
    )
    sync(tree / "camp_a", out)
    tags = _client(out).get_experiment(old).tags
    assert tags["mlflow.experimentKind"] == "custom_model_development"


def test_a_run_without_a_start_time_is_dated_by_its_folder(tree: Path, tmp_path: Path) -> None:
    import os

    run = tree / "camp_a" / "arm_crash"
    for f in (run / "resolved_config.json", run / "run_summary.json"):
        os.utime(f, (1_700_000_000, 1_700_000_000))
    out = tmp_path / "hub"
    res = sync(tree / "camp_a", out)
    started = _client(out).get_run(res["runs"]["arm_crash"][1]).info.start_time
    assert started == 1_700_000_000_000
