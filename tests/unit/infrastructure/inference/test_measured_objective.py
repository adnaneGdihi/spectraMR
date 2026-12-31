"""The objective of a reconstruction network at inference, and what cannot be adapted."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.measured_objective import (
    MeasuredObjective,
    as_measured,
    refuse_unadaptable,
)
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from tests.unit.pipelines._tensor_arm import tensor_arm

STEPS = InferenceAdaptationConfig(objective="kspace_consistency", steps=4, learning_rate=3e-3)


def test_what_has_no_measured_kspace_is_refused(tmp_path) -> None:
    config, _ = tensor_arm(tmp_path)
    refuse_unadaptable(config, "reconstruction", STEPS)
    with pytest.raises(ConfigurationError, match="is a sampler"):
        refuse_unadaptable(config, "diffusion", STEPS)
    replay = STEPS.model_copy(update={"objective": "replay"})
    with pytest.raises(ConfigurationError, match="its input is a session file"):
        refuse_unadaptable(config, "reconstruction", replay)
    domain = config.data.domain.model_copy(update={"output": "image"})
    image = config.model_copy(
        update={
            "data": config.data.model_copy(
                update={"domain": domain, "dataset_type": "nifti_paired"}
            )
        }
    )
    with pytest.raises(ConfigurationError, match="serves images"):
        refuse_unadaptable(image, "reconstruction", STEPS)


def test_input_and_target_in_scales_of_their_own_are_refused(tmp_path) -> None:
    config, _ = tensor_arm(tmp_path)
    given = {
        "enable_kspace_normalization": False,
        "normalization_type": "percentile",
        "normalization_kwargs": {"clamp": False, "out_range": [0.0, 1.0]},
    }
    processing = config.data.processing.model_copy(update=given)
    data = config.data.model_copy(update={"processing": processing})
    scaled = config.model_copy(update={"data": data})
    assert NormalizationPlan.from_config(scaled).image.enabled
    with pytest.raises(ConfigurationError, match="scales the input and the target separately"):
        refuse_unadaptable(scaled, "reconstruction", STEPS)


def test_a_prediction_becomes_the_kspace_of_the_coils() -> None:
    maps = torch.randn(2, 3, 8, 8, dtype=torch.complex64)
    image = torch.randn(2, 1, 8, 8, dtype=torch.complex64)
    measured = fft2c(maps * image)
    channels = torch.cat([image.real, image.imag], dim=1)
    assert torch.allclose(as_measured(channels, measured, "image", maps), measured, atol=1e-5)
    assert torch.equal(as_measured(measured, measured, "kspace", None), measured)
    with pytest.raises(ConfigurationError, match="no phase"):
        as_measured(image.abs(), measured, "image", maps)
    with pytest.raises(ConfigurationError, match="one image against 3 coils"):
        as_measured(channels, measured, "image", None)
    with pytest.raises(ConfigurationError, match="the predicted k-space is"):
        as_measured(measured[:, :2], measured, "kspace", None)


def _pairs(z: torch.Tensor) -> torch.Tensor:
    return torch.cat([z.real, z.imag], dim=1)


@pytest.mark.parametrize("name", ["kspace_consistency", "ssdu_holdout"])
def test_an_image_network_of_one_coil_is_adapted_to_its_kspace(name) -> None:
    torch.manual_seed(0)
    net = nn.Conv2d(2, 2, 3, padding=1)
    strategy = SimpleNamespace(model=net, output_domain="image", forward_tensor=net)
    config = SimpleNamespace(training=SimpleNamespace())
    lines = torch.zeros(16)
    lines[::2] = 1
    kspace = fft2c(torch.randn(1, 1, 16, 16, dtype=torch.complex64)) * lines
    x, batch = _pairs(ifft2c(kspace)), {"input": _pairs(kspace)}
    adaptation = STEPS.model_copy(update={"objective": name})
    objective = MeasuredObjective(config, strategy, adaptation)
    before = net.weight.detach().clone()
    with objective.on("a", x, batch, {}):
        assert not torch.equal(net.weight, before)
    assert torch.equal(net.weight, before)
    (row,) = objective.adapter.items
    assert row["objective_after"] < row["objective_before"]


def test_the_holdout_split_needs_the_zero_filled_image_of_one_coil() -> None:
    net = nn.Conv2d(2, 2, 1)
    strategy = SimpleNamespace(model=net, output_domain="image", forward_tensor=net)
    adaptation = STEPS.model_copy(update={"objective": "ssdu_holdout"})
    objective = MeasuredObjective(SimpleNamespace(training=None), strategy, adaptation)
    kspace = torch.randn(1, 4, 8, 8)
    with pytest.raises(ConfigurationError, match="zero-filled complex images of one coil"):
        objective.on("a", torch.randn(1, 2, 8, 8), {"input": kspace}, {})
