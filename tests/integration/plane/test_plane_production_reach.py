"""The production loader paths reach the plane, observed rather than read (non-negotiable 16).

``DataBuilder.build_train_val_loaders`` (the train/HPO/ablation path) and
``run_infer_through_director`` (``spectramr infer``) call ``DataPipelineDirector.build_dataloaders``
unchanged; after the flip that entry is the plane build. A spy records the director each one
built, and the legacy entry raises if anything reaches it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

pytest.importorskip("spectramr_io")

from spectramr.config.settings import TrainingSettings
from spectramr.core import seeding
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)
from tests.integration.plane._batches import write_arm

ARM = (
    Path(__file__).resolve().parents[3]
    / "experiments/active/experiment_12_pinn_reconstruction.yaml"
)
PLANE = "spectramr.data.plane."


@pytest.fixture
def directors(monkeypatch):
    """Every director whose ``build_dataloaders`` ran."""
    built: list[DataPipelineDirector] = []
    real = DataPipelineDirector.build_dataloaders

    def spy(self, *args, **kwargs):
        built.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(DataPipelineDirector, "build_dataloaders", spy)
    return built


def test_the_training_data_builder_serves_plane_loaders(tmp_path, monkeypatch, directors, caplog):
    from spectramr.infrastructure.training.builders.data_builder import DataBuilder

    settings = TrainingSettings.from_yaml(write_arm(ARM, tmp_path))
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan.for_data(settings))
    with caplog.at_level(logging.INFO):
        loaders = DataBuilder(settings).build_train_val_loaders().build()

    (director,) = directors
    assert director.plane_spec is not None
    for role in ("train", "val"):
        assert type(loaders[role]).__module__.startswith(PLANE), role
    digest = director.split_provenance.plane["plane_spec_digest"]
    assert f"data plane build: spec digest {digest}" in caplog.text
    assert next(iter(loaders["train"]))


def test_inference_serves_a_plane_loader_and_stamps_its_provenance(tmp_path, directors):
    from spectramr.pipelines.infer_director import run_infer_through_director
    from tests.unit.pipelines.test_infer_director import _arm_with

    config, inputs = _arm_with(tmp_path, {"pre_model": [{"name": "rss_coils_to_magnitude"}]})
    result = run_infer_through_director(
        config,
        inputs,
        predict=lambda x, _batch: x,
        output_dir=tmp_path / "out",
        device=torch.device("cpu"),
    )

    (director,) = directors
    assert director.plane_spec is not None
    assert result["data_plane"] == director.split_provenance.plane
    assert result["data_plane"]["plane_spec_digest"] == director.plane_spec.digest()
