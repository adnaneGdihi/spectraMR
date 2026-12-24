"""The audit refuses ``data.staging.mode: node_local`` on a route that cannot stage its files.

Planted through ``run_all_checks`` on a real ``TrainingSettings`` loaded from YAML, the same entry
point ``spectramr audit`` uses, so the check is observed firing rather than only defined.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from spectramr.config.schemas.base import CANONICAL_CONFIG_VERSION
from spectramr.config.settings import TrainingSettings
from spectramr.data.staging import routes as sr
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker


def _settings(tmp_path: Path, dataset_type: str, mode: str) -> TrainingSettings:
    doc = {
        "config_version": CANONICAL_CONFIG_VERSION,
        "data": {
            "train_path": "/tmp/t",
            "val_path": "/tmp/v",
            "dataset_type": dataset_type,
            "staging": {"mode": mode, "root": str(tmp_path / "stage")},
        },
        "optimization": {"optimizer": {"learning_rate": 1e-4}},
        "logging": {},
        "model": {"model_type": "unet"},
        "training": {"output_dir": "experiments/results/arm_alpha"},
        "metrics": {"output_dir": "experiments/results/arm_beta/metrics"},
    }
    if dataset_type == "preprocessed":  # k-space files with no image artifacts must say so
        doc["data"]["domain"] = {"output": "kspace"}
    path = tmp_path / "staging_arm.yaml"
    path.write_text(yaml.dump(doc))
    return TrainingSettings.from_yaml(str(path))


def _result(report, name: str):
    (hit,) = [r for r in report.results if r.check_name == "staging_routes_wired"]
    return hit


def test_planted_unstaged_route_under_node_local_is_refused(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sr.ROUTE_STAGING, "preprocessed", sr.Unstaged("planted"))
    config = _settings(tmp_path, "preprocessed", "node_local")
    report = ConfigHealthChecker().run_all_checks(config)
    hit = _result(report, "staging_routes_wired")
    assert not hit.passed
    assert "'preprocessed'" in hit.message and "not staged" in hit.message


def test_unstaged_route_with_staging_off_passes(tmp_path: Path) -> None:
    config = _settings(tmp_path, "preprocessed", "off")
    assert _result(ConfigHealthChecker().run_all_checks(config), "staging_routes_wired").passed


def test_staged_route_under_node_local_passes(tmp_path: Path) -> None:
    config = _settings(tmp_path, "nifti_paired", "node_local")
    assert _result(ConfigHealthChecker().run_all_checks(config), "staging_routes_wired").passed
