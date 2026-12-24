"""The ``{type, params}`` node: its shape is closed, and an absent slot reads as its default."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.child_node import ChildNode, child_node, child_type


@pytest.mark.parametrize(
    "value",
    [{"type": "a", "extra": 1}, {"params": {}}, {"type": ""}, "complex_unet", ["a"], None],
)
def test_a_node_with_an_extra_key_no_type_an_empty_type_or_another_shape_is_refused(value) -> None:
    with pytest.raises(ValueError, match=r"model\.model_kwargs\.mean must be \{type, params\}"):
        child_node(value, path="model.model_kwargs.mean")


def test_a_mapping_and_a_node_parse_to_the_same_frozen_node() -> None:
    node = child_node({"type": "a", "params": {"k": 1}}, path="p")
    assert node == ChildNode(type="a", params={"k": 1}) and child_node(node, path="p") is node
    with pytest.raises(ValidationError):
        node.type = "b"


def test_child_type_reads_the_declared_type_or_the_default() -> None:
    assert child_type({"mean": {"type": "x"}}, "mean", "complex_unet") == "x"
    assert child_type({}, "mean", "complex_unet") == "complex_unet"
    with pytest.raises(ValueError, match="must be"):
        child_type({"mean": "x"}, "mean", "complex_unet")


def test_the_backbone_slot_does_not_read_the_flat_backbone_type() -> None:
    assert child_type({"backbone_type": "dit"}, "backbone", "unet") == "unet"
    assert child_type({}, "backbone", "unet") == "unet"


def test_child_params_reads_the_declared_params_or_nothing() -> None:
    from spectramr.config.schemas.child_node import child_params

    assert child_params({"process": {"type": "x", "params": {"a": 1}}}, "process") == {"a": 1}
    assert child_params({}, "process") == {}


def test_a_declared_backbone_node_is_the_only_source_of_the_backbone_type() -> None:
    node = {"type": "dit", "params": {}}
    assert child_type({"backbone": node, "backbone_type": "hat"}, "backbone", "unet") == "dit"


def test_backbone_scope_is_none_for_a_legacy_non_node_backbone() -> None:
    from spectramr.config.schemas.child_node import backbone_scope

    assert backbone_scope({"backbone": "legacy_name"}) == "unet"
    assert backbone_scope({"backbone": {"type": "hat", "params": {}}}) == "hat"
    assert backbone_scope({"backbone": {"type": "hat", "params": {}, "extra": 1}}) == "unet"
