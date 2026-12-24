"""The counterfactual-healthy wrapper takes its generator as a ``{type, params}`` node."""

from __future__ import annotations

import pytest

from spectramr.models.generators.counterfactual_healthy_generator import (
    CounterfactualHealthyGenerator,
)
from spectramr.models.registry import MODEL_REGISTRY
from tests.utils.tiny_children import TinyStrict, register_tiny


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)
    capable = {**MODEL_REGISTRY["hypernetwork_contrast"], "class": TinyStrict}
    monkeypatch.setitem(MODEL_REGISTRY, "_tiny_contrast", capable)


def _build(node: object, **kwargs: object) -> CounterfactualHealthyGenerator:
    return CounterfactualHealthyGenerator(base=node, in_channels=3, out_channels=2, **kwargs)


def test_the_base_channels_default_to_the_wrappers_and_a_declared_one_wins() -> None:
    base = _build({"type": "_tiny_contrast"}).base
    assert isinstance(base, TinyStrict)
    assert (base.conv.in_channels, base.conv.out_channels) == (3, 2)
    base = _build({"type": "_tiny_contrast", "params": {"in_channels": 5, "width": 9}}).base
    assert (base.conv.in_channels, base.conv.out_channels, base.width) == (5, 2, 9)


def test_the_node_type_is_kept_for_provenance() -> None:
    assert _build({"type": "_tiny_contrast"}).base_name == "_tiny_contrast"


@pytest.mark.parametrize(
    ("node", "match"),
    [
        ({"type": "_tiny_strict"}, "does not declare supports_contrast_conditioning"),
        ({"type": "counterfactual_healthy"}, "cannot wrap itself"),
        ({"type": "_tiny_contrast", "params": {"nope": 1}}, "declares no parameter 'nope'"),
        ({"type": "no_such_model"}, "is not a registered"),
        ("_tiny_contrast", r"must be \{type, params\}"),
    ],
)
def test_a_node_the_slot_refuses_raises(node: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _build(node)


def test_a_negative_healthy_index_raises() -> None:
    with pytest.raises(ValueError, match="healthy_index"):
        _build({"type": "_tiny_contrast"}, healthy_index=-1)
