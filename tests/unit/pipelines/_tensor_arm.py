"""A small multi-coil k-space arm with a checkpoint, as ``infer`` meets it on disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from spectramr.config.settings import TrainingSettings
from tests.fixtures.frozen_checkpoint import write_checkpoint
from tests.unit.pipelines.test_infer_director import _arm_with

CPU = torch.device("cpu")


def tensor_arm(tmp_path: Path, *, returns: str = "kspace") -> tuple[TrainingSettings, list[Path]]:
    """``(settings, scans)``: four coils of k-space in; ``returns``: the domain of what comes out."""
    config, scans = _arm_with(tmp_path, {})
    modes = config.data.modes
    output = modes.infer.output.model_copy(update={"format": "h5"})
    modes = modes.model_copy(update={"infer": modes.infer.model_copy(update={"output": output})})
    raw: dict[str, Any] = config.model_dump(mode="json", exclude_unset=True, warnings=False)
    raw["data"] = config.data.model_copy(update={"modes": modes}).model_dump(
        mode="json", exclude_unset=True, warnings=False
    )
    for name in ("coil_maps_missing", "coil_maps_root", "coil_maps_recipe", "coil_maps_acs_size"):
        raw["data"].pop(name, None)
    raw["model"] = {
        "model_type": "standard_unet",
        "in_channels": 8,
        "out_channels": 8,
        "target_domain": returns,
        "model_kwargs": {"model_channels": 4, "channel_mult": [1, 2]},
    }
    raw["training"] = {"training_mode": "reconstruction", "epochs": 1, "output_domain": returns}
    raw["losses"] = {
        "policy": {"output_domain": returns},
        "image_losses": [{"name": "l1", "weight": 1.0}],
    }
    for name in ("workflow", "early_stopping", "metadata"):
        raw.pop(name, None)
    raw["validation"] = {"scoring": {"domain": "image"}}
    raw["metrics"] = {"compute": []}
    raw["reporting"] = {"enabled": False}
    return TrainingSettings.model_validate(raw), scans


def saved(config: TrainingSettings, run: Path, seed: int = 0) -> Path:
    """The checkpoint of a run directory of ``config``: untrained weights and the run's settings."""
    from spectramr.infrastructure.training.builders.model_builder import ModelBuilder

    torch.manual_seed(seed)
    model = ModelBuilder(config, CPU).build_generator().validate().build()["generator"]
    raw = config.model_dump(mode="json", exclude_unset=True, warnings=False)
    run.mkdir(parents=True)
    (run / "resolved_config.json").write_text(json.dumps({"_declared": raw}))
    return write_checkpoint(run / "best.pt", model)
