"""The attention residual scalars: who they are, how their learning rate is scaled, what is logged."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.models.blocks.attention import IdentityAtInitAttention
from spectramr.models.generators.attention_gamma_groups import (
    attention_gamma_telemetry,
    attention_gammas,
    parameter_norm_telemetry,
    split_attention_gamma_group,
)


class _Net(nn.Module):
    def __init__(self, blocks: int = 2) -> None:
        super().__init__()
        self.body = nn.Conv2d(4, 4, 3, padding=1)
        self.attention = nn.ModuleList(
            [IdentityAtInitAttention(nn.Conv2d(4, 4, 1)) for _ in range(blocks)]
        )


def _groups(net: nn.Module) -> list[dict]:
    return [{"params": list(net.parameters()), "lr": 5e-5, "weight_decay": 1e-4}]


def test_only_the_residual_scalars_are_selected() -> None:
    net = _Net(blocks=3)
    gammas = attention_gammas(net)
    assert len(gammas) == 3 and all(g.numel() == 1 for g in gammas)
    assert {id(g) for g in gammas} == {id(b.gamma) for b in net.attention}


def test_a_ratio_of_one_leaves_the_groups_untouched() -> None:
    net = _Net()
    groups = _groups(net)
    assert split_attention_gamma_group(groups, net, 5e-5, 1.0) is groups


def test_a_declared_ratio_moves_the_scalars_to_their_own_group() -> None:
    net = _Net()
    out = split_attention_gamma_group(_groups(net), net, 5e-5, 20.0)
    gamma_group = next(g for g in out if g.get("name") == "attention_gamma")
    assert gamma_group["lr"] == pytest.approx(1e-3)
    assert gamma_group["weight_decay"] == pytest.approx(1e-4)
    assert {id(p) for p in gamma_group["params"]} == {id(b.gamma) for b in net.attention}
    seen = [id(p) for g in out for p in g["params"]]
    assert len(seen) == len(set(seen)) == len(list(net.parameters()))


def test_a_declared_ratio_without_an_attention_block_raises() -> None:
    net = nn.Sequential(nn.Conv2d(4, 4, 3))
    with pytest.raises(ValueError, match="holds no attention residual scalar"):
        split_attention_gamma_group(_groups(net), net, 5e-5, 20.0)


def test_the_telemetry_reads_zero_until_a_block_switches_on() -> None:
    net = _Net()
    row = attention_gamma_telemetry(net)
    assert float(row["attention_gamma/mean_abs"]) == 0.0
    with torch.no_grad():
        net.attention[0].gamma.fill_(-0.4)
    row = attention_gamma_telemetry(net)
    assert float(row["attention_gamma/mean_abs"]) == pytest.approx(0.2)
    assert float(row["attention_gamma/max_abs"]) == pytest.approx(0.4)
    assert attention_gamma_telemetry(nn.Conv2d(4, 4, 3)) == {}


def test_the_scalar_grows_faster_under_the_ratio() -> None:
    """Same data and steps: the block behind a 20x scalar moves further from the identity."""

    def run(ratio: float) -> float:
        torch.manual_seed(0)
        net = _Net(blocks=1)
        groups = split_attention_gamma_group(_groups(net), net, 5e-5, ratio)
        opt = torch.optim.AdamW(groups, eps=1e-4)
        x, y = torch.randn(4, 4, 8, 8), torch.randn(4, 4, 8, 8)
        for _ in range(50):
            opt.zero_grad(set_to_none=True)
            (net.attention[0](net.body(x)) - y).abs().mean().backward()
            opt.step()
        return float(net.attention[0].gamma.abs())

    assert run(20.0) > 5 * run(1.0) > 0


def test_parameter_norms_cover_the_groups_the_model_holds_and_move_when_they_learn() -> None:
    net = _Net(blocks=1)
    net.dc_layer = nn.Linear(2, 1)
    net.contrast_embedding = nn.Embedding(3, 4)
    before = parameter_norm_telemetry(net)
    assert set(before) == {
        "param_norm/dc_layer",
        "param_norm/contrast_embedding",
        "param_norm/attention",
    }
    with torch.no_grad():
        net.dc_layer.weight.add_(1.0)
        net.attention[0].gamma.fill_(3.0)  # the scalar is reported by its own key, not here
    after = parameter_norm_telemetry(net)
    assert float(after["param_norm/dc_layer"]) != float(before["param_norm/dc_layer"])
    assert float(after["param_norm/attention"]) == float(before["param_norm/attention"])


def test_a_group_without_trainable_parameters_is_left_out() -> None:
    net = _Net(blocks=1)
    net.dc_layer = nn.Identity()
    assert set(parameter_norm_telemetry(net)) == {"param_norm/attention"}


def test_the_group_norm_is_the_l2_norm_of_all_its_parameters() -> None:
    from spectramr.models.generators.attention_gamma_groups import _l2

    params = [torch.nn.Parameter(torch.randn(3, 4)), torch.nn.Parameter(torch.randn(5))]
    expected = torch.sqrt(sum(p.detach().pow(2).sum() for p in params))
    torch.testing.assert_close(_l2(params), expected)
