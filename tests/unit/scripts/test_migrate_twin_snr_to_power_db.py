"""The twin-SNR migrator lowers only reached, declared values, once, and keeps comments."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "scripts" / "migrations" / "migrate_twin_snr_to_power_db.py"
_PMA = "experiments/inprogress/pma/experiment_pma_01_baseline.yaml"


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("_twin_snr_mig", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pre_migration_pma(tmp_path: Path) -> Path:
    text = (_ROOT / _PMA).read_text()
    text = text.replace(
        "snr_min: 11.9897  # power dB (was 15.0 amplitude)", "snr_min: 15.0  # keep me"
    ).replace("snr_max: 31.9897  # power dB (was 35.0 amplitude)", "snr_max: 35.0")
    arm = tmp_path / "pma.yaml"
    arm.write_text(text)
    return arm


def test_a_reached_arm_is_lowered_once_with_its_comment(mig, tmp_path) -> None:
    arm = _pre_migration_pma(tmp_path)
    assert mig.process(arm, apply=True).startswith("MIGRATED")
    text = arm.read_text()
    assert "snr_min: 11.9897  # power dB (was 15.0 amplitude) keep me" in text
    assert "snr_max: 31.9897  # power dB (was 35.0 amplitude)" in text
    assert mig.process(arm, apply=True).startswith("OK")  # rerun is a no-op


def test_a_non_v1_arm_is_reported_not_migrated(mig, tmp_path) -> None:
    arm = _pre_migration_pma(tmp_path)
    arm.write_text(arm.read_text().replace("config_version: '1.0'", "config_version: '6.0'"))
    before = arm.read_text()
    assert mig.process(arm, apply=True).startswith("NOTV1")
    assert arm.read_text() == before


def test_a_disabled_twin_is_unreached(mig, tmp_path) -> None:
    arm = _pre_migration_pma(tmp_path)
    arm.write_text(
        arm.read_text().replace(
            "  digital_twin:\n    enabled: true", "  digital_twin:\n    enabled: false"
        )
    )
    assert mig.process(arm, apply=True).startswith("UNREACH")


def test_flow_style_is_a_miss_not_a_silent_skip(mig, tmp_path) -> None:
    arm = tmp_path / "flow.yaml"
    arm.write_text(
        "config_version: '1.0'\nphysics: {digital_twin: {enabled: true, snr_min: 15.0}}\n"
    )
    assert mig.process(arm, apply=False).startswith("MISS")


def test_the_corpus_is_already_migrated() -> None:
    out = subprocess.run(
        [sys.executable, str(_SCRIPT), "experiments/inprogress/pma"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "WOULD" not in out.stdout
