"""The director stamps the data knobs a config declares that nothing reads (``declared_not_applied``)."""

import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from spectramr.config.settings import TrainingSettings
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.plane import director_build
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)


def _settings(tmp_path, extra: str = "") -> TrainingSettings:
    text = (
        textwrap.dedent("""
        config_version: '1.0'
        model: {model_type: standard_unet, in_channels: 1, out_channels: 1}
        training: {training_mode: reconstruction, epochs: 1}
        optimization: {optimizer: {type: adam, learning_rate: 0.001}}
        logging: {sinks: {dir: /tmp/logs}, tensorboard_enabled: false}
        data:
          dataset_type: synthetic
          sampling:
            patch_size: [32, 32, 1]
          loader:
            batch_size: 2
        """)
        + extra
    )
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return TrainingSettings.from_yaml(str(path))


class _Indexed(TensorDataset):
    def __init__(self) -> None:
        super().__init__(torch.zeros(2, 1, 8, 8))

    def split_records(self) -> list[dict]:
        return []


def _build(settings: TrainingSettings) -> DataPipelineDirector:
    datasets = (_Indexed(), _Indexed())

    def _train(_route, request, *, plan):
        return DataLoader(request.dataset, batch_size=1)

    with (
        patch.object(
            DatasetInstantiator, "create_datasets", staticmethod(lambda *a, **k: datasets)
        ),
        patch.object(director_build, "build_plane_train_loader", _train),
    ):
        director = DataPipelineDirector(settings)
        director.build_dataloaders(num_workers=0, pin_memory=False)
    return director


def test_the_default_stamps_nothing(tmp_path) -> None:
    assert _build(_settings(tmp_path)).split_provenance.declared_not_applied is None


def test_a_declared_cache_dir_is_stamped_as_not_applied(tmp_path) -> None:
    settings = _settings(tmp_path, "  caching: {cache_dir: /tmp/c}\n")
    stamp = _build(settings).split_provenance.declared_not_applied
    assert stamp == {"data.caching.cache_dir": "/tmp/c"}


def test_the_reader_cache_default_and_none_are_stamped(tmp_path) -> None:
    from spectramr.data.readers import read_cache

    off = SimpleNamespace(reader_cache_configure=lambda b: None)  # keep this process's cache
    with patch.object(read_cache, "native_extension", SimpleNamespace(extension_for=lambda *a: off, spectramr_io=off)):
        assert _build(_settings(tmp_path)).split_provenance.reader_cache["strategy"] == "auto"
        none = _settings(tmp_path, "  caching: {strategy: none}\n")
        assert _build(none).split_provenance.reader_cache == {"strategy": "none", "applied": False}


def test_a_ram_reader_cache_is_configured_and_stamped_with_its_bound(tmp_path) -> None:
    from spectramr.data.readers import read_cache

    budgets: list[int] = []
    fake = SimpleNamespace(reader_cache_configure=budgets.append)
    settings = _settings(tmp_path, "  caching: {strategy: ram, ram_budget_mb: 64}\n")
    with patch.object(read_cache, "native_extension", SimpleNamespace(extension_for=lambda *a: fake, spectramr_io=fake)):
        stamp = _build(settings).split_provenance.reader_cache
    assert budgets == [64 << 20], "the parent process is configured once"
    assert stamp["applied"] and stamp["total_bound_mb"] == (stamp["num_workers"] + 1) * 64


def test_the_route_and_its_layout_are_stamped(tmp_path) -> None:
    route = _build(_settings(tmp_path)).split_provenance.dataset_route
    assert route["name"] == "synthetic"
    assert route["layout"]["axes"] == ["plane0", "plane1", "depth"]
    assert route["layout"]["container"] == "subject"


def test_a_route_with_no_declared_layout_is_stamped_undeclared(tmp_path, monkeypatch) -> None:
    from spectramr.data import layout

    monkeypatch.setattr(layout, "ROUTE_LAYOUTS", {})
    route = _build(_settings(tmp_path)).split_provenance.dataset_route
    assert route == {"name": "synthetic", "layout": "undeclared"}


def test_the_retired_manifest_roles_route_raises_instead_of_resolving(tmp_path) -> None:
    from spectramr.data.staging.routes import route_for

    roles = SimpleNamespace(inputs=[{"manifest": "/m/a.json"}], targets=[], auxiliary=[])
    data = SimpleNamespace(dataset_type="kspace", manifest_roles=roles)
    with pytest.raises(ValueError, match=r"manifest_roles.*retired"):
        route_for(data)


def test_the_coil_plan_is_stamped(tmp_path) -> None:
    stamp = _build(_settings(tmp_path)).split_provenance.coils
    assert (stamp["route"], stamp["derived_mode"], stamp["loader_mode"]) == (
        "synthetic",
        "none",
        None,
    )
    assert stamp["block"] == {
        "compression": "none",
        "combine": "none",
        "domain": "kspace",
        "channels": "complex",
    }


def test_the_noise_gate_decision_is_stamped_off_and_on(tmp_path) -> None:
    assert _build(_settings(tmp_path)).split_provenance.noise_gate["applied"] is False
    settings = _settings(tmp_path, "  input_contrast: {name: ULF_64mT, noise_gate: true}\n")
    stamp = _build(settings).split_provenance.noise_gate
    assert stamp["applied"] is True
    assert stamp["keys"] == {"input": "data.input_contrast"}
