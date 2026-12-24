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
