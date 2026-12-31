"""The FSDP shard-planning helpers behave as before in their own module."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch.nn as nn

from spectramr.infrastructure.distributed.fsdp_wrap_plan import (
    _resolve_layer_classes,
    _resolve_mixed_precision_policy,
    _select_units,
)


def test_unknown_mixed_precision_and_layer_names_raise():
    assert _resolve_mixed_precision_policy(None) is None
    with pytest.raises(ValueError, match="Unknown FSDP mixed_precision"):
        _resolve_mixed_precision_policy("fp8")
    with pytest.raises(ValueError, match=r"match no nn\.Module subclass"):
        _resolve_layer_classes(("NoSuchLayerClass",))


def test_transformer_block_policy_selects_matching_layers_deepest_first():
    model = nn.Sequential(nn.Sequential(nn.Linear(2, 2)), nn.Linear(2, 2))
    cfg = SimpleNamespace(auto_wrap_policy="transformer_block", transformer_layer_cls=("Linear",))
    assert _select_units(model, cfg) == ["0.0", "1"]
    assert _select_units(model, SimpleNamespace(auto_wrap_policy="none")) == []


class _Declares(nn.Module):
    shard_blocks = ("blocks", "head")

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(2, 2) for _ in range(2))
        self.head = nn.Linear(2, 2)


def test_declared_blocks_are_the_modules_the_class_names():
    model = nn.ModuleDict({"inner": _Declares()})
    cfg = SimpleNamespace(auto_wrap_policy="declared_blocks")
    found = _select_units(model, cfg)
    assert sorted(found) == ["inner.blocks.0", "inner.blocks.1", "inner.head"]


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        (("ghost",), "names 'ghost', which it does not have"),
        (("nested",), "'nested.inner' has no forward"),
        ((), "declares shard_blocks"),
    ],
)
def test_a_declaration_that_shards_nothing_raises(declared, message):
    class Wrong(_Declares):
        shard_blocks = declared

    model = Wrong()
    model.nested = nn.ModuleDict({"inner": nn.ModuleList()})
    with pytest.raises(ValueError, match=message):
        _select_units(model, SimpleNamespace(auto_wrap_policy="declared_blocks"))
