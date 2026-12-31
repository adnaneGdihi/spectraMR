"""A term the strategy computes itself has no module to build; an unknown name still raises."""

from __future__ import annotations

import pathlib

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.builders.loss_builder import LossBuilder

_ARM = pathlib.Path("experiments/inprogress/physics_driven/experiment_12_pinn_reconstruction.yaml")


def _build(path: pathlib.Path) -> dict:
    cfg = TrainingSettings.from_yaml(str(path))
    return LossBuilder(cfg, torch.device("cpu")).build_reconstruction_losses().build()


def test_an_inline_entry_is_left_to_the_strategy() -> None:
    losses = _build(_ARM)
    assert "l2" in losses
    assert "pinn" not in losses


def test_an_unknown_name_still_raises(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "arm.yaml"
    path.write_text(_ARM.read_text().replace("- name: pinn", "- name: no_such_loss"))
    with pytest.raises((ConfigurationError, ValueError)):
        _build(path)
