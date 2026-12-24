"""The loader's line mask reads Re/Im pairs: a route that serves complex coils is refused at build."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.plane.datasets.universal import UniversalMRIDataset

REPO = Path(__file__).resolve().parents[4]
CONTROL = "learnable_acquisition/control_m4raw_fixed_8x_unet.yaml"
COILS, SIZE = 4, 256


def _config(**kw) -> TransformChainConfig:
    base = {
        "patch_size": (32, 48, 1),
        "dataset_type": "kspace",
        "coil_processing_mode": "none",
        "trajectory_type": "cartesian",
        "acceleration": 4,
        "center_fraction": 0.08,
        "mask_direction": "x",
    }
    return TransformChainConfig(**{**base, **kw})


@pytest.mark.parametrize("role", ["train", "val"])
def test_a_line_mask_over_complex_coils_is_refused_when_the_chain_is_built(role) -> None:
    with pytest.raises(ValueError, match="real_interleaved"):
        build_transform_chain(_config(), role)


@pytest.mark.parametrize(
    "kw",
    [
        {"coil_processing_mode": "flatten"},
        {"coil_processing_mode": "svd"},
        {"coil_processing_mode": "rss_image"},
        {"dataset_type": "m4raw"},  # its loader interleaves in mode none
        {"acceleration": 1},
        {"acceleration": 1, "keep_measurement": "acquired", "phase_encode_axis": -1},
    ],
)
def test_the_served_layouts_the_physics_slot_reads_still_build(kw) -> None:
    assert build_transform_chain(_config(**kw), "val").transforms


def test_the_learnable_acquisition_control_serves_a_masked_sample(tmp_path) -> None:
    arm = TrainingSettings.from_yaml(REPO / "experiments/inprogress" / CONTROL)
    config = chain_config_from_settings(arm)
    rng = np.random.default_rng(0)
    kspace = rng.standard_normal((1, COILS, SIZE, SIZE, 2)).astype("f4").view("c8")[..., 0]
    path = tmp_path / "2022061003_T101.h5"
    with h5py.File(path, "w") as f:
        f["kspace"] = kspace
    mode, obeyed = config.coil_plan.handoff("kspace")
    item = UniversalMRIDataset(
        [{"primary_path": str(path), "file_id": path.stem, "slice_index": 0}],
        coil_processing_mode=mode,
        coil_plan=obeyed,
        transform=build_transform_chain(config, "val"),
    )[0]
    assert item["input"].data.shape == (arm.model.in_channels, SIZE, SIZE, 1)
    mask = item["mask"].data
    assert 0 < float(mask.mean()) < 0.5
    torch.testing.assert_close(item["input"].data, item["target"].data * mask)
