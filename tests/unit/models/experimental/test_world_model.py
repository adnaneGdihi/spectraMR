from typing import Any, cast

import pytest
import torch

from spectramr.models.experimental.world_model import GenerativeWorldModel


def test_without_treatments_the_module_is_the_single_image_one():
    model = GenerativeWorldModel()
    assert not model.reads_course
    assert not any(k.startswith("change") for k in model.state_dict())
    assert model(torch.rand(1, 1, 64 * 2, 64 * 2)).shape == (1, 1, 128, 128)
    with pytest.raises(ValueError, match="num_treatments"):
        model(torch.rand(1, 1, 128, 128), torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int64))


def test_a_new_forecaster_returns_no_change_and_needs_the_course():
    model = GenerativeWorldModel(in_channels=5, out_channels=5, num_treatments=4)
    x = torch.randn(2, 5, 128, 128)
    days, treatment = torch.tensor([[30.0], [90.0]]), torch.tensor([[0], [3]])
    assert torch.equal(model(x, days, treatment), x)
    with pytest.raises(ValueError, match="num_treatments"):
        model(x)
    code = model.change.code(days, treatment)
    assert code[1].tolist()[2:] == [0.0, 0.0, 0.0, 1.0]


def test_a_closed_change_gate_passes_the_input_through_exactly():
    model = GenerativeWorldModel(
        image_size=128, in_channels=5, out_channels=5, num_treatments=4, change_gate=True
    ).eval()
    torch.nn.init.ones_(model.generator.fc2.bias)  # a change everywhere, held back by the gate
    x, days, treatment = (
        torch.rand(2, 5, 128, 128),
        torch.tensor([30.0, 60.0]),
        torch.tensor([0, 1]),
    )
    out = model(x, days, treatment)
    assert out.shape == (2, 6, 128, 128)
    assert torch.equal(out[:, :5], x)
    torch.nn.init.constant_(cast(torch.Tensor, cast(Any, model.change.gate).bias), 2.0)
    assert not torch.equal(model(x, days, treatment)[:, :5], x)
    with pytest.raises(ValueError, match="num_treatments"):
        GenerativeWorldModel(change_gate=True)


def test_the_earlier_visit_and_its_date_change_the_forecast():
    model = GenerativeWorldModel(in_channels=5, out_channels=5, num_treatments=2, reads_history=True)
    x, days, treatment = torch.rand(2, 5, 128, 128), torch.tensor([30.0, 60.0]), torch.tensor([0, 1])
    before, gap = torch.rand(2, 5, 128, 128), torch.tensor([30.0, 30.0])
    assert torch.equal(model(x, days, treatment, before, gap), x)  # a new one forecasts no change
    torch.nn.init.normal_(model.change.head.weight, std=0.1)
    first = model(x, days, treatment, before, gap)
    assert not torch.allclose(first, model(x, days, treatment, x, gap))
    assert not torch.allclose(first, model(x, days, treatment, before, 2 * gap))
    with pytest.raises(ValueError, match="reads_history"):
        model(x, days, treatment)
    with pytest.raises(ValueError, match="reads_history"):
        GenerativeWorldModel(reads_history=True)


def test_the_swin_encoder_reads_across_its_windows():
    model = GenerativeWorldModel(encoder="swin")
    x = torch.rand(1, 1, 128, 128, requires_grad=True)
    out = model.encoder(x)
    assert out.shape == (1, 256, 32, 32) and model(x).shape == x.shape
    out[0, :, 0, 0].sum().backward()
    assert x.grad[0, 0, 40:, :].abs().sum() > 0  # beyond the first 32 x 32 window
    with pytest.raises(ValueError, match="multiples of 32"):
        model(torch.rand(1, 1, 144, 144))
    with pytest.raises(ValueError, match="encoder"):
        GenerativeWorldModel(encoder="mock")
