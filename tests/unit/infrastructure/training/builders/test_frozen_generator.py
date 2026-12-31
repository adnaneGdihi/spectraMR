"""The scan agent's mapper is loaded before the parallel wrap, into the network and its shadow."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.builders import frozen_generator, model_builder
from tests.utils.minimal_settings import minimal_settings_for


def _config(agent):
    return SimpleNamespace(
        training=SimpleNamespace(multi_parameter=SimpleNamespace(scan_agent=agent))
    )


def test_a_run_without_an_agent_loads_nothing() -> None:
    network = torch.nn.Linear(2, 2)
    cpu = torch.device("cpu")
    assert frozen_generator.load_scan_agent_mapper(_config(None), network, cpu) is None
    empty = SimpleNamespace(training=None)
    assert frozen_generator.load_scan_agent_mapper(empty, network, cpu) is None


def test_the_weights_reach_the_network_and_stay_trainable(monkeypatch) -> None:
    def load(network, path, part, device, **declared):
        network.requires_grad_(False).weight.fill_(3.0)
        return (str(path), part, declared)

    monkeypatch.setattr(frozen_generator, "load_frozen", load)
    network = torch.nn.Linear(2, 2)
    network.bias.requires_grad_(False)
    mapper = SimpleNamespace(checkpoint="m.safetensors", training_people="unknown", sha256=None)
    got = frozen_generator.load_scan_agent_mapper(
        _config(SimpleNamespace(mapper=mapper)),
        network, torch.device("cpu"),
    )  # fmt: skip
    assert got == ("m.safetensors", "generator", {"training_people": "unknown", "sha256": None})
    assert network.weight.requires_grad and not network.bias.requires_grad
    assert float(network.weight[0, 0]) == 3.0


def test_the_model_builder_copies_its_shadow_from_the_loaded_network(monkeypatch) -> None:
    def load(config, generator, device):
        with torch.no_grad():
            next(generator.parameters()).fill_(3.0)
        return "weights"

    monkeypatch.setattr(model_builder, "load_scan_agent_mapper", load)
    base = minimal_settings_for("reconstruction").model_dump(exclude_unset=True)
    model = {"model_type": "unet", "in_channels": 1, "out_channels": 1, "model_kwargs": {}}
    settings = TrainingSettings.model_validate(base | {"ema": {"enabled": True}, "model": model})
    builder = model_builder.ModelBuilder(settings, torch.device("cpu"), warm_start=True)
    builder.build_generator().build_ema()
    assert builder.generator_weights == "weights" and builder.ema is not None
    assert float(next(builder.ema.module.parameters()).min()) == 3.0
