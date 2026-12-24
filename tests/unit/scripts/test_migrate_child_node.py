"""The child-node migrator reshapes the PGGS mappings, reports every key and refuses doubt."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "migrations" / "migrate_child_node.py"

ARM = """\
# top comment survives
model:
  model_type: pggs_pipeline
  in_channels: 2
  out_channels: 2
  model_kwargs:
    tto_steps: 5
    pags_model:
      type: physics_aware_gaussian_splatter
      model_kwargs:
        output_type: cloud
        input_ch: 2
        output_ch: 2
        embed_dim: 64
    lpd_model:
      type: latent_gaussian_diffusion
      model_kwargs:
        input_ch: 2
        output_ch: 2
        hidden_dim: 64
        condition_on_mri: true
data:
  batch_size: 1  # kept
"""


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("_migrate_child_node", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(mig, tmp_path, text: str):
    path = tmp_path / "arm.yaml"
    path.write_text(text)
    status, notes = mig.process(path, apply=True)
    return status, notes, path.read_text()


def test_the_table_agrees_with_the_relocation_records(mig) -> None:
    mig.check_against_relocations()


def test_the_nested_pggs_mappings_become_nodes_with_standard_names(mig, tmp_path) -> None:
    status, notes, out = _run(mig, tmp_path, ARM)
    assert status.startswith("MIGRATED")
    assert "# top comment survives" in out and "# kept" in out
    assert yaml.safe_load(out)["model"]["model_kwargs"] == {
        "tto_steps": 5,
        "pags": {"type": "physics_aware_gaussian_splatter"},
        "lpd": {
            "type": "latent_gaussian_diffusion",
            "params": {
                "in_channels": 2,
                "out_channels": 2,
                "base_channels": 64,
                "conditional_translation": True,
            },
        },
    }
    assert len(notes) == 8
    assert any("embed_dim=64 -> dead:" in n for n in notes)
    assert any("output_type='cloud' -> intrinsic:" in n for n in notes)


def test_the_flat_shape_with_model_type_and_an_unlisted_key(mig, tmp_path) -> None:
    arm = ARM.replace(
        "    pags_model:\n      type: physics_aware_gaussian_splatter\n      model_kwargs:\n"
        "        output_type: cloud\n        input_ch: 2\n        output_ch: 2\n        embed_dim: 64\n",
        "    pags_model:\n      model_type: medgs\n      num_gaussians: 500\n",
    )
    status, _, out = _run(mig, tmp_path, arm)
    assert status.startswith("MIGRATED")
    assert yaml.safe_load(out)["model"]["model_kwargs"]["pags"] == {
        "type": "medgs",
        "params": {"num_gaussians": 500},
    }


def test_a_channel_count_that_disagrees_with_the_pipeline_is_refused(mig, tmp_path) -> None:
    arm = ARM.replace(
        "        input_ch: 2\n        output_ch: 2\n        embed_dim",
        "        input_ch: 1\n        output_ch: 2\n        embed_dim",
    )
    status, _, out = _run(mig, tmp_path, arm)
    assert status.startswith("REFUSED") and "model.in_channels" in status
    assert out == arm


def test_a_commented_child_block_is_refused(mig, tmp_path) -> None:
    arm = ARM.replace("        hidden_dim: 64\n", "        # width\n        hidden_dim: 64\n")
    status, _, out = _run(mig, tmp_path, arm)
    assert status.startswith("REFUSED") and out == arm


def test_another_model_type_is_left_alone(mig, tmp_path) -> None:
    arm = ARM.replace("model_type: pggs_pipeline", "model_type: unet")
    status, _, out = _run(mig, tmp_path, arm)
    assert status.startswith("OK") and out == arm
