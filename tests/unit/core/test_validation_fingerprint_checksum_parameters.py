"""``checksum_parameters`` (SPEC-LIFECYCLE-001 X5), one test per shape."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from spectramr.core.validation_fingerprint import checksum_parameters


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dc = nn.Linear(2, 2)
        self.backbone = nn.Linear(2, 2)


def test_checksum_is_deterministic() -> None:
    net = _Net()
    assert checksum_parameters(net, ["dc.weight"]) == checksum_parameters(net, ["dc.weight"])


def test_changing_a_named_weight_changes_the_checksum() -> None:
    net = _Net()
    before = checksum_parameters(net, ["dc.weight"])
    with torch.no_grad():
        net.dc.weight[0, 0] += 1.0
    assert checksum_parameters(net, ["dc.weight"]) != before


def test_changing_an_unnamed_weight_leaves_the_checksum_unchanged() -> None:
    net = _Net()
    before = checksum_parameters(net, ["dc.weight"])
    with torch.no_grad():
        net.backbone.weight[0, 0] += 1.0
    assert checksum_parameters(net, ["dc.weight"]) == before


def test_a_float64_change_below_float32_resolution_is_unseen() -> None:
    """Documented limit: the checksum reads float32 bit patterns."""
    net = _Net().double()
    before = checksum_parameters(net, ["dc.weight"])
    with torch.no_grad():
        net.dc.weight[0, 0] += 1e-12
    assert checksum_parameters(net, ["dc.weight"]) == before


def test_a_name_the_model_does_not_hold_raises() -> None:
    with pytest.raises(KeyError):
        checksum_parameters(_Net(), ["dc.nope"])
