"""The backbone-node migrator moves a family's flat keys and keeps the arm's comments."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "migrations" / "migrate_backbone_node.py"
)

ARM = """\
model:
  model_type: kspace_cold_diffusion
  model_kwargs:
    backbone_type: hat
    # the published window
    window_size: 8
    depth: 6
    heads: 6
    attention_type: none
"""


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("_migrate_backbone_node", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_hat_arm_moves_into_the_node_with_its_comments(mig, tmp_path) -> None:
    path = tmp_path / "arm.yaml"
    path.write_text(ARM)
    assert mig.process(path, apply=True).startswith("MIGRATED")
    out = path.read_text()
    assert "# the published window" in out
    assert yaml.safe_load(out)["model"]["model_kwargs"] == {
        "backbone": {"type": "hat", "params": {"window_size": 8, "num_layers": 6, "num_heads": 6}},
        "attention_type": "none",
    }


def test_an_unmigrated_backbone_is_left_alone(mig, tmp_path) -> None:
    path = tmp_path / "arm.yaml"
    path.write_text(ARM.replace("hat", "mamba_unet"))
    assert mig.process(path, apply=True).startswith("OK")
    assert path.read_text() == ARM.replace("hat", "mamba_unet")
