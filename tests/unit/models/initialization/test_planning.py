"""Protection is resolved by parameter identity, so no second path or tied alias bypasses it."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.models.initialization import mark_init_protected
from spectramr.models.initialization.initializer import initialize_weights
from spectramr.models.initialization.planning import plan_initialization

KAIMING = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")


def test_a_marked_parent_protects_a_layer_first_reached_through_an_unmarked_one() -> None:
    torch.manual_seed(0)
    model = nn.Module()
    conv = nn.Conv2d(4, 4, 3)
    model.first = nn.Sequential(conv)  # registered first, so named_modules() names it here
    model.gate = mark_init_protected(nn.Sequential(conv), "deliberate")
    model.filler = nn.Linear(4, 4)
    held = conv.weight.detach().clone()

    report = initialize_weights(model, KAIMING, seed=1)

    assert torch.equal(conv.weight, held)
    assert report.protected == {"gate": "deliberate"}
    assert set(report.skipped["protected"]) == {"first.0.weight", "first.0.bias"}
    assert report.reinitialised == {"Linear": 2}


def test_a_tied_weight_stays_protected_whichever_alias_is_visited_first() -> None:
    torch.manual_seed(0)
    model = nn.Module()
    model.alias = nn.Linear(8, 8)
    model.owner = nn.Linear(8, 8)
    model.alias.weight = model.owner.weight
    mark_init_protected(model.owner, "deliberate", params=("weight",))
    model.filler = nn.Linear(4, 4)
    held = model.owner.weight.detach().clone()

    report = initialize_weights(model, KAIMING, seed=1)

    assert torch.equal(model.owner.weight, held)
    assert "alias.weight" in report.skipped["protected"]
    assert report.protected == {"owner": "deliberate"}


def test_a_tied_unprotected_weight_is_drawn_once() -> None:
    model = nn.Module()
    model.a = nn.Linear(4, 4)
    model.b = nn.Linear(4, 4)
    model.b.weight = model.a.weight
    plan = plan_initialization(model, KAIMING)
    weights = [w for item in plan.items for w in item.weights]
    assert len(weights) == 1 and weights[0] is model.a.weight


def test_a_protected_complex_half_keeps_its_pair_whole() -> None:
    from spectramr.models.layers.complex_conv import ComplexConv2d

    model = nn.Module()
    model.c = ComplexConv2d(2, 2, 3)
    mark_init_protected(model.c, "half", params=("weight_real",))
    plan = plan_initialization(model, KAIMING)
    assert not any(item.weights for item in plan.items)
    assert {"c.weight_real", "c.weight_imag"} <= set(plan.skipped["protected"])
