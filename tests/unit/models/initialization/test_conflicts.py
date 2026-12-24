"""The conflict detector: each deliberate-initialisation shape it claims, planted and refused."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch import nn

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.models.initialization import mark_init_protected
from spectramr.models.initialization.conflicts import InitializationConflict, weight_conflict
from spectramr.models.initialization.initializer import initialize_weights

KAIMING = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")


def _per_out_channel(conv: nn.Conv2d) -> None:
    w = torch.arange(conv.weight.shape[0], dtype=torch.float32).add_(1.0).mul_(0.01)
    conv.weight.copy_(w.view(-1, 1, 1, 1).expand_as(conv.weight))


def _per_out_channel_transposed(conv: nn.ConvTranspose2d) -> None:
    w = torch.arange(conv.weight.shape[1], dtype=torch.float32).add_(1.0).mul_(0.01)
    conv.weight.copy_(w.view(1, -1, 1, 1).expand_as(conv.weight))


PLANTS: dict[str, tuple[Callable[[], nn.Module], Callable[[nn.Module], None], str]] = {
    "dirac_conv": (
        lambda: nn.Conv2d(4, 4, 3, padding=1),
        lambda m: nn.init.dirac_(m.weight),
        "identity",
    ),
    "depthwise_dirac": (
        lambda: nn.Conv2d(4, 4, 3, padding=1, groups=4),
        lambda m: nn.init.dirac_(m.weight, groups=4),
        "identity",
    ),
    "eye_linear": (lambda: nn.Linear(6, 6), lambda m: nn.init.eye_(m.weight), "identity"),
    "scaled_rect_eye": (
        lambda: nn.Linear(6, 4),
        lambda m: m.weight.copy_(0.5 * torch.eye(4, 6)),
        "identity",
    ),
    "per_out_channel_conv": (lambda: nn.Conv2d(3, 4, 3), _per_out_channel, "per-channel"),
    "per_out_channel_transposed": (
        lambda: nn.ConvTranspose2d(3, 4, 2),
        _per_out_channel_transposed,
        "per-channel",
    ),
    "one_element_nonzero": (lambda: nn.Linear(1, 1), lambda m: m.weight.fill_(1.0), "one-element"),
    "one_element_zero": (lambda: nn.Linear(1, 1), lambda m: m.weight.zero_(), "one-element"),
    "constant": (lambda: nn.Linear(4, 4), lambda m: m.weight.fill_(0.3), "constant"),
}


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_each_planted_shape_is_refused(plant: str) -> None:
    build, set_weight, why = PLANTS[plant]
    torch.manual_seed(0)
    model = nn.ModuleDict({"layer": build(), "filler": nn.Linear(4, 4)})
    with torch.no_grad():
        set_weight(model["layer"])
        if model["layer"].bias is not None:
            model["layer"].bias.zero_()
    held = model["filler"].weight.detach().clone()
    with pytest.raises(InitializationConflict, match=rf"layer\.weight \({why}"):
        initialize_weights(model, KAIMING, seed=1)
    assert torch.equal(model["filler"].weight, held), "the detector must run before any write"


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_a_marked_plant_is_kept(plant: str) -> None:
    build, set_weight, _ = PLANTS[plant]
    model = nn.ModuleDict({"layer": build(), "filler": nn.Linear(4, 4)})
    with torch.no_grad():
        set_weight(model["layer"])
    held = model["layer"].weight.detach().clone()
    mark_init_protected(model["layer"], "deliberate")
    initialize_weights(model, KAIMING, seed=1)
    assert torch.equal(model["layer"].weight, held)


@pytest.mark.parametrize(
    "layer",
    [
        nn.Linear(1, 8),  # a time or sigma embedding: one input column per row
        nn.Linear(8, 1),
        nn.Conv2d(1, 4, 1),
        nn.Conv2d(4, 4, 1, groups=4),  # depthwise 1x1: one element per channel
        nn.Conv2d(4, 4, 3, groups=4),
        nn.ConvTranspose2d(4, 2, 4, stride=2),
        nn.Conv3d(2, 4, 3),
    ],
    ids=lambda m: repr(m).split("(")[0] + str(tuple(m.weight.shape)),
)
def test_default_constructor_weights_never_trip_it(layer: nn.Module) -> None:
    for seed in range(5):
        torch.manual_seed(seed)
        layer.reset_parameters()
        assert weight_conflict(layer.weight) is None


def test_a_raw_one_element_parameter_is_never_a_target() -> None:
    model = nn.Module()
    model.scalar = nn.Parameter(torch.tensor([1.0]))
    model.lin = nn.Linear(4, 4)
    initialize_weights(model, KAIMING, seed=1)
    assert model.scalar.item() == 1.0
