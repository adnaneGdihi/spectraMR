"""``build_child``: the node is validated, forced wins, and the child is the factory's own build."""

from __future__ import annotations

import subprocess
import sys

import pytest

from spectramr.config.schemas.child_node import ChildNode
from spectramr.models.factories.child_builder import build_child
from tests.utils.tiny_children import TinyParent, TinyStrict, register_tiny


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def test_the_child_is_built_with_defaults_under_params_under_forced() -> None:
    parent = TinyParent(2, 3, child={"type": "_tiny_strict", "params": {"width": 9}})
    assert isinstance(parent.child, TinyStrict) and parent.child.width == 9
    assert parent.child.conv.in_channels == 2 and parent.child.conv.out_channels == 3
    assert parent.side.conv.in_channels == 1  # the slot's default, since params did not declare it


def test_a_declared_param_wins_over_a_default_and_the_node_may_be_a_node() -> None:
    parent = TinyParent(side=ChildNode(type="_tiny_strict", params={"in_channels": 5}))
    assert parent.side.conv.in_channels == 5


def test_a_node_with_defects_raises_every_defect_joined() -> None:
    bad = {"type": "_tiny_strict", "params": {"in_channels": 3, "nope": 1}}
    with pytest.raises(ValueError, match=r"forced.*\|.*declares no parameter 'nope'"):
        TinyParent(child=bad)


def test_the_parents_own_mistakes_are_type_errors() -> None:
    node = {"type": "_tiny_strict"}
    with pytest.raises(TypeError, match="declares no child slot"):
        build_child(TinyParent, "ghost", node)
    with pytest.raises(TypeError, match="not listed on the slot"):
        build_child(TinyParent, "child", node, forced={"width": 1})
    with pytest.raises(TypeError, match="not listed on the slot"):
        build_child(TinyParent, "child", node, defaults={"in_channels": 1})


def test_the_child_state_dict_equals_a_direct_factory_build() -> None:
    from spectramr.models.factories.model_factory import get_model_factory

    direct = get_model_factory().create_generator(
        "_tiny_strict", in_channels=2, out_channels=2, width=4
    )
    built = TinyParent(2, 2).child
    assert [(k, v.shape) for k, v in built.state_dict().items()] == [
        (k, v.shape) for k, v in direct.state_dict().items()
    ]


def test_the_slots_are_reachable_from_a_cold_import_of_the_package_alone() -> None:
    code = (
        "from spectramr.models.init_registry import populate_model_registry;"
        "populate_model_registry();"
        "from spectramr.models.child_slots import child_slots;"
        "from spectramr.models.registry import get_model_class;"
        "print(sorted(child_slots(get_model_class('posterior_direction_head'))),"
        "sorted(child_slots(get_model_class('kernel_prediction_denoiser'))))"
    )
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "['direction', 'mean'] ['kernel']"
