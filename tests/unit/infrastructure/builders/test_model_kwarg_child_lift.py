"""Lifting a flat key into the child nodes that own it: fan-out, conflicts, and the node's type."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.builders.model_kwarg_child_lift import (
    complete_child_types,
    lift_child_key,
)
from spectramr.infrastructure.builders.model_kwarg_relocation_table import Relocation
from tests.utils.tiny_children import TinyParent, register_tiny

_FEATURES = Relocation(("child.params.width", "side.params.width"), "child", "d", "why", ("p",))
_TYPE = Relocation(("child.type",), "child", "d", "why", ("p",))


def test_a_key_is_written_to_every_target_as_its_own_copy() -> None:
    kept: dict = {}
    slots = lift_child_key(kept, "width", [1, 2], _FEATURES, path="snap")
    assert slots == {"child", "side"}
    assert kept == {
        "child": {"params": {"width": [1, 2]}},
        "side": {"params": {"width": [1, 2]}},
    }
    kept["child"]["params"]["width"].append(3)
    assert kept["side"]["params"]["width"] == [1, 2]


def test_a_target_declared_with_another_value_raises_and_an_equal_one_does_not() -> None:
    declared = {"child": {"type": "_tiny_loose", "params": {"width": 4}}}
    lift_child_key(declared, "width", 4, _FEATURES, path="snap")
    with pytest.raises(ValueError, match=r"child\.params\.width=4; the snapshot cannot say which"):
        lift_child_key(declared, "width", 5, _FEATURES, path="snap")
    with pytest.raises(ValueError, match=r"child\.type='_tiny_loose'"):
        lift_child_key(declared, "child_type", "_tiny_strict", _TYPE, path="snap")


def test_a_slot_that_is_not_a_node_cannot_be_lifted_into() -> None:
    with pytest.raises(ValueError, match="is not a node"):
        lift_child_key({"child": "complex_unet"}, "width", 1, _FEATURES, path="snap")


def test_a_node_without_a_type_takes_the_default_nodes_type_or_raises(monkeypatch) -> None:
    register_tiny(monkeypatch)
    kept = {"child": {"params": {"width": 1}}}
    complete_child_types(kept, {"child"}, TinyParent, path="snap")
    assert kept["child"]["type"] == "_tiny_strict"
    done = {"child": {"type": "_tiny_loose"}}
    complete_child_types(done, {"child"}, TinyParent, path="snap")
    assert done["child"]["type"] == "_tiny_loose"

    class Required:
        def __init__(self, child) -> None: ...

    with pytest.raises(ValueError, match="no default child node"):
        complete_child_types({"child": {"params": {}}}, {"child"}, Required, path="snap")
