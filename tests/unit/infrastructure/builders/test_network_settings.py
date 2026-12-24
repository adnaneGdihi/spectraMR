"""Loading another run's weights names the network settings that differ from that run."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spectramr.infrastructure.logging.provenance import config_fingerprint
from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
from spectramr.infrastructure.training.strategies import distillation_strategy
from spectramr.infrastructure.training.strategies.privileged_learning_strategy import (
    PrivilegedLearningStrategy,
)
from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config
from tests.fixtures.manifest_stub import stub_manifest
from tests.fixtures.run_state_files import write_run_state
from tests.utils.minimal_settings import minimal_settings_for

_MAMBA = {"d_state": 16, "linearization_mode": "morton"}
_PARENT = {"features": (32, 64), "mamba_config": _MAMBA}


def _settings(**model: Any) -> Any:
    settings = minimal_settings_for("reconstruction")
    update = {"model_kwargs": _PARENT, **model}
    return settings.model_copy(update={"model": settings.model.model_copy(update=update)})


def _parent_checkpoint(run: Path, *, record: bool = True, **model: Any) -> Path:
    settings = _settings(**model)
    run.mkdir()
    if record:
        write_resolved_config(run, settings, run_id="parent")
    return write_run_state(
        run / "best.safetensors",
        {"generator": torch.nn.Linear(2, 2).state_dict()},
        manifest=stub_manifest(config_fingerprint=config_fingerprint(settings)),
    )


def _warm_start(checkpoint: Path, **model: Any) -> None:
    builder: Any = object.__new__(ModelBuilder)
    builder._config = _settings(checkpoint_path=str(checkpoint), **model)
    builder._warm_start(torch.nn.Linear(2, 2))


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (
            {"model_kwargs": {**_PARENT, "mamba_config": {"d_state": 16}}},
            "model.model_kwargs.mamba_config.linearization_mode: 'morton' -> 'not set'",
        ),
        (
            {
                "model_kwargs": {
                    **_PARENT,
                    "mamba_config": {**_MAMBA, "linearization_mode": "raster"},
                }
            },
            "model.model_kwargs.mamba_config.linearization_mode: 'morton' -> 'raster'",
        ),
        (
            {"model_kwargs": {**_PARENT, "mask_ratio": 0.0}},
            "model.model_kwargs.mask_ratio: 'not set' -> 0.0",
        ),
        ({"output_activation": "tanh"}, "model.output_activation: None -> 'tanh'"),
        ({"model_type": "another"}, "-> 'another'"),
    ],
    ids=["dropped", "changed", "added", "model_field", "model_type"],
)
def test_a_changed_setting_is_named(tmp_path, caplog, change, named) -> None:
    checkpoint = _parent_checkpoint(tmp_path / "parent")
    with caplog.at_level(logging.WARNING):
        _warm_start(checkpoint, **change)
    assert named in caplog.text
    assert "changes 1 network setting(s)" in caplog.text


def test_equal_settings_do_not_warn(tmp_path, caplog) -> None:
    checkpoint = _parent_checkpoint(tmp_path / "parent")
    with caplog.at_level(logging.INFO):
        _warm_start(checkpoint)
    assert "model settings match" in caplog.text
    assert "network setting(s)" not in caplog.text


def test_a_checkpoint_without_its_record_says_it_was_not_compared(tmp_path, caplog) -> None:
    checkpoint = _parent_checkpoint(tmp_path / "parent", record=False)
    with caplog.at_level(logging.INFO):
        _warm_start(checkpoint, model_kwargs={})
    assert "were not compared" in caplog.text


def _privileged_teacher(checkpoint: Path, **model: Any) -> torch.nn.Module:
    strategy: Any = object.__new__(PrivilegedLearningStrategy)
    strategy.config, strategy.device = _settings(**model), None
    strategy._teacher_checkpoint = str(checkpoint)
    return strategy._load_teacher(torch.nn.Linear(2, 2))


def test_a_privileged_teacher_of_another_network_is_refused(tmp_path) -> None:
    checkpoint = _parent_checkpoint(tmp_path / "teacher")
    assert _privileged_teacher(checkpoint).training is False
    with pytest.raises(ValueError, match=r"mask_ratio: 'not set' -> 0\.5"):
        _privileged_teacher(checkpoint, model_kwargs={**_PARENT, "mask_ratio": 0.5})


@pytest.mark.parametrize("changed", [False, True])
def test_a_distillation_teacher_is_compared_as_the_class_it_is(
    tmp_path, caplog, monkeypatch, changed
) -> None:
    """The student's own type may differ from the teacher's; that alone is no change."""
    checkpoint = _parent_checkpoint(tmp_path / "teacher", model_type="cross_attention_oracle_unet")
    monkeypatch.setattr(distillation_strategy, "_build_teacher", lambda _: torch.nn.Linear(2, 2))
    strategy: Any = object.__new__(distillation_strategy.ConcreteDistillationStrategy)
    strategy._owned_modules, strategy._owned_wrappers = {}, {}
    strategy.device = torch.device("cpu")
    kwargs = {**_PARENT, "num_heads": 4} if changed else _PARENT
    strategy.config = SimpleNamespace(
        model=_settings(model_kwargs=kwargs).model,
        training=SimpleNamespace(distillation=SimpleNamespace(teacher_checkpoint=str(checkpoint))),
    )
    with caplog.at_level(logging.INFO):
        strategy._load_teacher()
    assert ("model.model_kwargs.num_heads: 'not set' -> 4" in caplog.text) is changed
    assert ("model settings match" in caplog.text) is not changed


def test_the_module_can_be_the_first_import() -> None:
    """It sits between the builders and the checkpoint reader, which import each other's users."""
    code = "import spectramr.infrastructure.builders.network_settings"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
