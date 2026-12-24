"""The resolver resolves each child node as a generator of its own, gated by the child's contract."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders.child_kwargs import resolve_child_nodes
from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
from spectramr.models.child_slots import ChildSlot
from spectramr.models.registry import get_model_class
from tests.utils.tiny_children import TinyParent, register_tiny

ARMS = Path(__file__).resolve().parents[4] / "experiments/inprogress/n2n_repetition"


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def _config(**fields: object) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(model_type="_tiny_parent", model_kwargs={}, **fields)
    )


def test_a_default_node_is_materialised_and_a_strict_child_takes_only_what_it_names() -> None:
    kwargs: dict = {}
    resolve_child_nodes(_config(width=7, z_dim=256), TinyParent, None, kwargs)
    assert kwargs["child"] == {"type": "_tiny_strict", "params": {"width": 7}}
    assert kwargs["side"]["params"] == {"width": 7}


def test_a_var_kwargs_child_takes_the_swept_fields_as_it_did_through_its_parent() -> None:
    kwargs = {"child": {"type": "_tiny_loose", "params": {"width": 2}}}
    resolve_child_nodes(_config(width=7, z_dim=256), TinyParent, None, kwargs)
    assert kwargs["child"]["params"] == {"width": 2, "z_dim": 256}  # authored wins over the sweep


def test_an_unswept_slot_takes_none_of_the_parents_top_level_fields() -> None:
    class Unswept(TinyParent):
        child_slots: ClassVar = {"child": ChildSlot(forced=frozenset({"in_channels"}), swept=False)}

    kwargs = {"child": {"type": "_tiny_loose", "params": {"width": 2}}}
    resolve_child_nodes(_config(width=7, z_dim=256), Unswept, None, kwargs)
    assert kwargs["child"]["params"] == {"width": 2}


def test_a_forced_key_is_never_injected_and_a_node_with_defects_is_left_as_authored() -> None:
    kwargs = {"child": {"type": "_tiny_strict", "params": {"in_channels": 9}}}
    resolve_child_nodes(_config(in_channels=2), TinyParent, None, kwargs)
    assert kwargs["child"] == {"type": "_tiny_strict", "params": {"in_channels": 9}}
    kwargs = {"child": {"type": "_nope"}}
    resolve_child_nodes(_config(), None, "_tiny_parent", kwargs)
    assert kwargs["child"] == {"type": "_nope"}


def test_the_resolver_resolves_the_children_of_a_real_arm_through_the_children_contracts() -> None:
    settings = TrainingSettings.from_yaml(ARMS / "n2n_p_posterior_directions_m4raw.yaml")
    kwargs = resolve_generator_kwargs(
        settings, model_cls=get_model_class("posterior_direction_head"), device=torch.device("cpu")
    )
    for slot in ("mean", "direction"):
        params = kwargs[slot]["params"]
        assert kwargs[slot]["type"] == "complex_unet" and params["attention_type"] == "dual_domain"
        assert params["dc_method"] == "hard" and not {"in_channels", "out_channels"} & set(params)
