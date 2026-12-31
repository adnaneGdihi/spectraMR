"""The weights of an adapted item, and their return."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.adaptation import ItemAdapter


def _net() -> nn.Module:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.BatchNorm2d(2), nn.Conv2d(2, 1, 1))
    net[0].weight.requires_grad_(False)
    return net


def _config(**more) -> InferenceAdaptationConfig:
    given = {"objective": "kspace_consistency", "steps": 3, "learning_rate": 1e-2, **more}
    return InferenceAdaptationConfig(**given)


def _state(net: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in net.state_dict().items()}


def _same(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def test_the_weights_change_for_the_item_and_come_back() -> None:
    net = _net().train()  # the batch statistics move too
    adapter, before = ItemAdapter(net, _config()), _state(net)
    flags = [p.requires_grad for p in net.parameters()]
    x = torch.randn(2, 1, 8, 8)

    def objective(_: torch.Generator) -> torch.Tensor:
        return (net(x) - 3.0).square().mean()

    with torch.no_grad():  # as the pipeline calls it
        for item in ("a", "b"):
            with adapter.on(item, objective):
                assert not _same(before, _state(net))
            assert _same(before, _state(net))
    assert [p.requires_grad for p in net.parameters()] == flags
    assert all(p.grad is None for p in net.parameters())
    first, second = adapter.items
    assert first["objective_after"] < first["objective_before"]
    assert {**first, "item": ""} == {**second, "item": ""}, "an item saw the one before it"


def test_the_weights_come_back_from_an_item_that_fails() -> None:
    net = _net()
    adapter, before = ItemAdapter(net, _config(learning_rate=1.0)), _state(net)
    with (
        pytest.raises(ValueError, match="adaptation to a: the objective went from"),
        adapter.on("a", lambda _: net[0].bias.sum() * float("nan")),
    ):
        pass
    assert _same(before, _state(net))
    with pytest.raises(RuntimeError, match="later"), adapter.on("b", lambda _: net[0].bias.sum()):
        raise RuntimeError("later")
    assert _same(before, _state(net))


def test_only_the_named_parameters_move_and_a_name_without_one_raises() -> None:
    net = _net()
    adapter, before = ItemAdapter(net, _config(parameters=("2.",))), _state(net)
    x = torch.randn(2, 1, 8, 8)
    with adapter.on("a", lambda _: (net(x) - 3.0).square().mean()):
        moved = {k for k, v in _state(net).items() if not torch.equal(v, before[k])}
    assert {k for k in moved if "weight" in k or "bias" in k} == {"2.weight", "2.bias"}
    with pytest.raises(ConfigurationError, match="no parameter name contains"):
        ItemAdapter(net, _config(parameters=("2.", "decoder")))


def test_the_first_step_gives_the_objective_before_and_costs_no_forward() -> None:
    net, seen = _net(), []
    x = torch.randn(2, 1, 8, 8)

    def objective(_: torch.Generator) -> torch.Tensor:
        value = (net(x) - 3.0).square().mean()
        seen.append(float(value.detach()))
        return value

    adapter = ItemAdapter(net, _config(steps=3))
    with adapter.on("a", objective):
        pass
    assert len(seen) == 4  # three steps and the objective after them
    (row,) = adapter.items
    assert (row["objective_before"], row["objective_after"]) == (seen[0], seen[-1])


def test_complex_parameters_are_adapted_and_restored() -> None:
    net = nn.Module()
    net.w = nn.Parameter(torch.tensor([1.0 + 1.0j]))
    adapter = ItemAdapter(net, _config())
    with adapter.on("a", lambda _: net.w.abs().square().sum()):
        assert net.w.detach().abs() < 2**0.5
    assert net.w.item() == 1.0 + 1.0j
