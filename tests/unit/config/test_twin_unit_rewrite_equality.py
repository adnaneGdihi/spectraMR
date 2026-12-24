"""The mm rewrite of the inprogress arms keeps every motion level in pixels (default_1mm: mm == px)."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import yaml

from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

_ROOT = Path(__file__).resolve().parents[3] / "experiments" / "inprogress"
#: arm -> the pixel value its ``max_translation`` held before the rewrite.
_TWIN_ARMS = {
    "cold_diffusion/experiment_12_image_cold_diffusion.yaml": 15.0,
    "cold_diffusion/experiment_12_image_cold_diffusion_v2.yaml": 15.0,
}
#: These set a training/tto motion block, not the twin; they keep their pixel key.
_NOT_TWIN_ARMS = (
    "vf/experiment_vf_hyper_mamba_single_task_v2.yaml",
    "vf/experiment_vf_hyper_mamba_meta_v2.yaml",
    "vf/experiment_vf_tto_v2.yaml",
)


@pytest.mark.parametrize("arm, old_px", sorted(_TWIN_ARMS.items()))
def test_converted_arm_has_its_old_pixel_value(arm, old_px):
    doc = yaml.safe_load((_ROOT / arm).read_text())
    assert doc["config_version"] == "1.0"
    kwargs = dict(doc["model"]["model_kwargs"]["digital_twin_kwargs"])
    assert "max_translation" not in kwargs
    accepted = inspect.signature(DigitalTwinSimulator.__init__).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    kwargs["im_size"] = tuple(kwargs["im_size"])
    sim = DigitalTwinSimulator(**kwargs)
    assert sim.fov_source == "default_1mm" and sim.voxel_spacing_mm == (1.0, 1.0)
    assert sim.max_translation == old_px


@pytest.mark.parametrize("arm", _NOT_TWIN_ARMS)
def test_training_motion_arms_are_not_twin_arms(arm):
    doc = yaml.safe_load((_ROOT / arm).read_text())
    assert "max_translation" not in (doc.get("physics", {}).get("digital_twin") or {})
    block = doc["training"].get("motion") or doc["training"]["tto"]
    assert block["max_translation"] == 5.0
