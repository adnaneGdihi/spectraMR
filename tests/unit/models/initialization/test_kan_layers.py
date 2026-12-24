"""Nothing inside a KAN layer is re-initialised; convs around KAN layers still are.

The classification lives in ``kan_classes.py``, written independently of the declaration
mechanism; the source scan there turns this red when a new KAN-family class is unfiled.
"""

from __future__ import annotations

import importlib

import pytest
import torch
from torch import nn

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.models.initialization.initializer import initialize_weights
from spectramr.models.initialization.protection import protected_type_reason
from spectramr.models.layers.kan.kan_convs.kan_conv import KANConv2DLayer
from tests.unit.models.initialization.kan_classes import (
    KAN_BASES,
    KAN_COMPOSITES,
    KAN_LAYERS,
    NOT_KAN,
    source_scan,
)

KAIMING = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")
_GROUPS = {"layer": KAN_LAYERS, "base": KAN_BASES, "composite": KAN_COMPOSITES, "not": NOT_KAN}


def _cls(key: str) -> type:
    module, name = key.rsplit(".", 1)
    return getattr(importlib.import_module(f"spectramr.models.{module}"), name)


def test_every_kan_family_class_is_filed_exactly_once() -> None:
    filed = [k for group in _GROUPS.values() for k in group]
    assert len(filed) == len(set(filed)), "a class is filed in two groups"
    scanned = source_scan()
    assert not scanned - set(filed), f"unfiled KAN-family classes: {sorted(scanned - set(filed))}"
    assert not set(filed) - scanned, f"stale entries: {sorted(set(filed) - scanned)}"


@pytest.mark.parametrize("key", sorted(KAN_LAYERS))
def test_every_kan_layer_class_is_declared(key: str) -> None:
    cls = _cls(key)
    assert protected_type_reason(object.__new__(cls)) is not None, key


@pytest.mark.parametrize("key", sorted(KAN_COMPOSITES | KAN_BASES))
def test_no_composite_is_declared_whole(key: str) -> None:
    cls = _cls(key)
    if isinstance(cls, type) and issubclass(cls, nn.Module):
        assert protected_type_reason(object.__new__(cls)) is None, key


def test_a_kan_conv_layer_keeps_its_base_conv_and_the_conv_beside_it_moves() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(KANConv2DLayer(4, 4, 3, padding=1), nn.Conv2d(4, 4, 3))
    kan = {n: p.detach().clone() for n, p in model[0].named_parameters()}
    plain = model[1].weight.detach().clone()

    report = initialize_weights(model, KAIMING, seed=1)

    assert all(torch.equal(p, kan[n]) for n, p in model[0].named_parameters())
    assert not torch.equal(model[1].weight, plain)
    assert report.protected["0"].startswith("KAN layer")
    assert {"0.base_conv.weight"} <= set(report.skipped["protected"])
