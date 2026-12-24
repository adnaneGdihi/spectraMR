"""The mask-direction migration declares each arm class's behaviour-preserving value."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "migrations" / "declare_mask_direction.py"
)

_M4RAW = """\
# keep this comment
config_version: '1.0'
data:
  dataset_type: m4raw
  loader:
    batch_size: 2
undersampling:
  base_acceleration: 4.0
  center_fraction: 0.08
"""

_KSPACE = """\
data:
  dataset_type: kspace
undersampling:
  base_acceleration: 4.0
"""


@pytest.fixture
def migrator():
    spec = importlib.util.spec_from_file_location("_declare_mask_direction", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _arm(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "arm.yaml"
    path.write_text(text)
    return path


def test_an_m4raw_arm_declares_phase_on_the_acquired_frame(migrator, tmp_path) -> None:
    path = _arm(tmp_path, _M4RAW)
    result = migrator.process(path, apply=True, load_check=False)
    assert result.startswith("SET"), result
    out = yaml.safe_load(path.read_text())
    assert out["undersampling"]["mask_direction"] == "phase"
    assert out["data"]["acquisition"] == {
        "phase_encode_axis": -1,
        "acquired_pe_lines": {"FLAIR": 198, "T1": 195, "T2": 195},
    }
    assert "# keep this comment" in path.read_text()


def test_a_kspace_arm_declares_y_and_adds_no_acquisition_block(migrator, tmp_path) -> None:
    path = _arm(tmp_path, _KSPACE)
    assert migrator.process(path, apply=True, load_check=False).startswith("SET")
    out = yaml.safe_load(path.read_text())
    assert out["undersampling"]["mask_direction"] == "y"
    assert "acquisition" not in out["data"]


@pytest.mark.parametrize("dataset", ["kspace", "fastmri_kspace"])
def test_fastmri_arms_take_the_unchanged_y_declaration(migrator, tmp_path, dataset) -> None:
    path = _arm(tmp_path, _KSPACE.replace("dataset_type: kspace", f"dataset_type: {dataset}"))
    assert migrator.process(path, apply=True, load_check=False).startswith("SET")
    assert yaml.safe_load(path.read_text())["undersampling"]["mask_direction"] == "y"


def test_a_dry_run_writes_nothing(migrator, tmp_path) -> None:
    path = _arm(tmp_path, _KSPACE)
    assert migrator.process(path, apply=False, load_check=False).startswith("WOULD")
    assert path.read_text() == _KSPACE


def test_an_arm_on_another_dataset_is_a_miss(migrator, tmp_path) -> None:
    path = _arm(tmp_path, _KSPACE.replace("kspace", "nifti"))
    assert migrator.process(path, apply=True, load_check=False).startswith("MISS")
    assert path.read_text() == _KSPACE.replace("kspace", "nifti")


def test_an_already_declared_arm_is_left_alone(migrator, tmp_path) -> None:
    text = _KSPACE.replace(
        "base_acceleration: 4.0", "base_acceleration: 4.0\n  mask_direction: 'y'"
    )
    path = _arm(tmp_path, text)
    assert migrator.process(path, apply=True, load_check=False).startswith("OK")
    assert path.read_text() == text
