"""One rule set for a node in a slot: every defect shape is planted, and a good node is clean."""

from __future__ import annotations

import inspect

import pytest

from spectramr.models.child_slots import (
    ChildSlot,
    child_default,
    child_node_defects,
    child_node_findings,
    child_slots,
)
from tests.utils.tiny_children import TinyParent, register_tiny


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def _defects(slot: str, node: object, owner: type = TinyParent) -> list[str]:
    return child_node_defects(owner, slot, node)


def test_a_node_that_fits_has_no_defect() -> None:
    assert _defects("child", {"type": "_tiny_strict", "params": {"width": 8}}) == []
    assert _defects("child", {"type": "_tiny_loose", "params": {"anything": 1}}) == []


def test_an_unknown_type_is_refused_with_the_closest_names() -> None:
    (msg,) = _defects("child", {"type": "_tiny_strct"})
    assert "_tiny_parent.child" in msg and "not a registered model" in msg and "_tiny_strict" in msg


def test_an_undeclared_param_of_a_strict_child_is_refused_but_a_var_kwargs_child_passes() -> None:
    (msg,) = _defects("child", {"type": "_tiny_strict", "params": {"nope": 1}})
    assert "_tiny_parent.child.params.nope" in msg and "accepted" in msg
    assert _defects("child", {"type": "_tiny_loose", "params": {"nope": 1}}) == []


def test_a_missing_required_param_is_refused_unless_a_slot_forces_or_defaults_it() -> None:
    (msg,) = _defects("child", {"type": "_tiny_needy"})
    assert "requires ['depth']" in msg
    assert _defects("child", {"type": "_tiny_needy", "params": {"depth": 2}}) == []


def test_a_forced_key_in_params_is_a_conflict_a_defaulted_one_is_not() -> None:
    (msg,) = _defects("child", {"type": "_tiny_strict", "params": {"in_channels": 3}})
    assert "set by the parent (forced)" in msg and "child.params.in_channels" in msg
    assert _defects("side", {"type": "_tiny_strict", "params": {"in_channels": 3}}) == []


def test_a_type_of_another_role_or_registry_is_refused(monkeypatch) -> None:
    (role,) = _defects("child", {"type": "_tiny_disc"})
    assert "registered as a discriminator" in role
    monkeypatch.setattr(TinyParent, "child_slots", {"child": ChildSlot(registry="no_such_registry")})
    (reg,) = _defects("child", {"type": "_tiny_strict"})
    assert "unknown child registry 'no_such_registry'" in reg


def test_types_and_capability_admission(monkeypatch) -> None:
    forced = frozenset({"in_channels", "out_channels"})
    only = ChildSlot(forced=forced, types=frozenset({"_tiny_loose"}))
    monkeypatch.setattr(TinyParent, "child_slots", {"child": only})
    (msg,) = _defects("child", {"type": "_tiny_strict"})
    assert "not admitted" in msg and _defects("child", {"type": "_tiny_loose"}) == []
    capable = ChildSlot(forced=forced, capability="supports_contrast_conditioning")
    monkeypatch.setattr(TinyParent, "child_slots", {"child": capable})
    (msg,) = _defects("child", {"type": "_tiny_strict"})
    assert "does not declare supports_contrast_conditioning" in msg


@pytest.mark.parametrize("node", ["_tiny_strict", {"type": "_tiny_strict", "oops": 1}, 3])
def test_a_node_of_the_wrong_shape_is_one_finding_at_the_slot(node) -> None:
    (finding,) = child_node_findings(TinyParent, "child", node)
    assert finding.key == "child" and "must be {type, params}" in finding.message


def test_findings_carry_dotted_keys_and_an_undeclared_slot_is_the_parents_bug() -> None:
    keys = {
        f.key
        for f in child_node_findings(
            TinyParent, "child", {"type": "_tiny_strict", "params": {"x": 1}}
        )
    }
    assert keys == {"child.params.x"}
    with pytest.raises(TypeError, match="declares no child slot"):
        child_node_defects(TinyParent, "ghost", {"type": "_tiny_strict"})


def test_the_default_node_is_read_from_the_signature() -> None:
    assert child_default(TinyParent, "child").type == "_tiny_strict"


def test_every_child_slot_of_every_registered_model_is_a_constructor_parameter() -> None:
    from spectramr.models.registry import MODEL_REGISTRY

    for name, entry in MODEL_REGISTRY.items():
        params = inspect.signature(entry["class"].__init__).parameters
        assert set(child_slots(entry["class"])) <= set(params), name


def test_a_slot_that_defaults_to_none_has_no_default_node() -> None:
    from spectramr.models.child_slots import child_default
    from spectramr.models.generators.score_based_diffusion_generator import (
        ScoreBasedDiffusionGenerator,
    )

    assert child_default(ScoreBasedDiffusionGenerator, "denoising_model") is None
