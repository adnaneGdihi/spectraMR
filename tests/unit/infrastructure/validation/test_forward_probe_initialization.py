"""``audit --probe`` initialises the model the way training does (spec T11)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from spectramr.core import seeding
from spectramr.infrastructure.training.builders.model_builder import ModelBuilder
from spectramr.infrastructure.validation import forward_probe
from spectramr.models.blocks import complex_channel_gain
from tests.fixtures.tiny_kspace_settings import tiny_settings

KAIMING = {"scheme": "kaiming_normal", "nonlinearity": "relu"}


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list:
    reports: list = []
    real = forward_probe.initialize_weights

    def spy(*args, **kwargs):
        reports.append(real(*args, **kwargs))
        return reports[-1]

    monkeypatch.setattr(forward_probe, "initialize_weights", spy)
    return reports


def test_the_probe_applies_the_scheme_training_applies(
    tmp_path: Path, captured: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tiny_settings(tmp_path, "complex_unet", initialization=KAIMING)
    # A run installs SeedPlan.from_settings(settings); the builder reads that plan, the probe rebuilds it.
    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan.from_settings(settings))
    torch.manual_seed(42)  # the layers the scheme does not redraw come from the global RNG
    trained = ModelBuilder(settings, torch.device("cpu")).build_generator().initialization
    torch.manual_seed(42)
    forward_probe.synthetic_forward_probe(settings, device="cpu", backward=False)
    assert len(captured) == 1
    probed = captured[0]
    assert probed.scheme == "kaiming_normal"
    assert probed.reinitialised == trained.reinitialised
    assert probed.initial_weights_sha256 == trained.initial_weights_sha256


def test_an_unmarked_zero_layer_fails_the_probe(
    tmp_path: Path, captured: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(complex_channel_gain, "mark_init_protected", lambda module, *a, **k: module)
    settings = tiny_settings(tmp_path, "complex_unet", initialization=KAIMING)
    result = forward_probe.synthetic_forward_probe(settings, device="cpu", backward=False)
    assert not result.passed
    assert result.category == "instantiation"
    assert result.yaml_keys == ["model.initialization.scheme"]
    assert "set deliberately by their module" in result.message
