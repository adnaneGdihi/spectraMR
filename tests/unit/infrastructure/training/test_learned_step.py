"""A frozen network as a chain step, against closed forms of small registered models."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from spectramr.config.schemas.training.learned_step import LearnedStepConfig
from spectramr.infrastructure.checkpointing.frozen import write_training_record
from spectramr.infrastructure.training import learned_step as module
from spectramr.infrastructure.training.learned_step import (
    STEP_RUNNERS,
    build_learned_step,
    register_step_runner,
)
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class
from tests.fixtures.frozen_checkpoint import write_checkpoint

CPU = torch.device("cpu")
KW = {"features": 4, "num_layers": 3, "num_cascades": 1, "blur_cutoff": 0.5}


@pytest.fixture
def step_config(tmp_path):
    populate_model_registry()
    torch.manual_seed(0)
    model = get_model_class("modl_ulf")(**KW)
    path = write_checkpoint(tmp_path / "w.pt", model)

    def make(**kw):
        base: dict[str, Any] = {"model": "modl_ulf", "checkpoint": str(path), "model_kwargs": KW,
                "provides": ["contrast"], "training_people": "unknown"}  # fmt: skip
        return LearnedStepConfig(**(base | kw))

    return make, model.eval(), path


def test_the_step_is_the_saved_network_on_the_scaled_volume(step_config):
    make, model, _ = step_config
    volume = 50.0 * torch.rand(5, 32, 32, generator=torch.Generator().manual_seed(1))
    out = build_learned_step(make(percentile=100.0, batch_size=2), CPU)(volume, seed=0)
    with torch.no_grad():
        expected = model((volume / volume.max())[:, None])[:, 0].clamp_min(0) * volume.max()
    assert torch.allclose(out, expected, atol=1e-3)


def test_the_scale_is_the_percentile_and_brighter_voxels_are_cut(step_config, monkeypatch):
    make, _, _ = step_config
    monkeypatch.setitem(STEP_RUNNERS, "same", (lambda m, x, g: x, frozenset()))
    volume = torch.arange(1.0, 101.0).reshape(1, 10, 10)
    out = build_learned_step(make(percentile=50.0, runner="same"), CPU)(volume, seed=0)
    assert float(out.max()) == pytest.approx(51.0, abs=1.0)
    assert torch.allclose(out[volume <= 50], volume[volume <= 50])


def test_a_runner_draws_from_the_seed(step_config, monkeypatch):
    make, _, _ = step_config
    monkeypatch.setattr(module, "STEP_RUNNERS", dict(STEP_RUNNERS))

    @register_step_runner("draw", "sigma")
    def _draw(model, x, generator, *, sigma):
        return x + sigma * torch.randn(x.shape, generator=generator)

    step = build_learned_step(make(runner="draw", runner_kwargs={"sigma": 1.0}), CPU)
    x = torch.ones(2, 8, 8)
    assert torch.equal(step(x, seed=4), step(x, seed=4))
    assert not torch.equal(step(x, seed=4), step(x, seed=5))


@pytest.mark.parametrize(
    ("bad", "match"),
    [({"model": "no_such_model"}, "no_such_model"),
     ({"model_kwargs": {**KW, "colour": 1}}, "colour"),
     ({"runner": "guess"}, "guess"),
     ({"runner": "field_bridge"}, "takes runner_kwargs"),
     ({"training_people": "record"}, "no record")],
)  # fmt: skip
def test_what_the_config_gets_wrong_raises(step_config, bad, match):
    with pytest.raises(Exception, match=match):
        build_learned_step(step_config[0](**bad), CPU)


def test_the_stamp_and_the_people(step_config):
    make, _, path = step_config
    write_training_record(path, "ulf_paired", ["0011"])
    step = build_learned_step(make(training_people="record"), CPU)
    stamp = step.stamp()
    assert (stamp["status"], stamp["step"]) == ("SIMULATED", "modl_ulf")
    assert len(stamp["sha256"]) == 64 and len(stamp["training_people"]) == 1
    with pytest.raises(ValueError, match="trained on 1"):
        step.refuse_people(["sub-0011"], use="scored")
    with pytest.raises(ValueError, match="percentile of the volume is 0"):
        step(torch.zeros(1, 32, 32), seed=0)
    with pytest.raises(ValueError, match="real"):
        step(torch.zeros(1, 1, 32, 32), seed=0)
