"""Planted violations for the live half of the one-name-per-class gate.

The live registries are read once (``live_inputs``: imports and populates, builds no
model), then each plant mutates a *copy* of one table and runs the gate's own
``live_entries`` and ratchet over it. The live registries are never written to, so the
plants cannot leak into the gate when both run in one session.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("torch")

_ARCH = Path(__file__).resolve().parents[3] / "tests" / "architecture"
BASELINE = _ARCH / "baselines" / "one_name_per_class.txt"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_live_plant_{name}", _ARCH / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


live = _load("_name_surfaces_live")
ratchet = _load("_name_ratchet")


@pytest.fixture(scope="module")
def inputs() -> dict[str, Any]:
    return live.live_inputs()


def _planted(inputs: dict[str, Any], key: str, mutate, baseline: Path = BASELINE) -> set[str]:
    """Entries the plant adds over the unplanted tree, as the ratchet reports them."""
    planted = dict(inputs)
    planted[key] = copy.copy(inputs[key])
    mutate(planted[key])
    before = ratchet.check(baseline, live.live_entries(inputs), "unused", update=False)
    after = ratchet.check(baseline, live.live_entries(planted), "unused", update=False)
    return after - before


def _unique_class(table: dict[str, Any]) -> str:
    """A name whose target no other name in ``table`` shares, so a plant starts a group.

    Strategy targets are dotted-path strings, compared by value; classes by identity.
    """

    def key(value: Any) -> Any:
        return value if isinstance(value, str) else id(value)

    counts: dict[Any, int] = {}
    for value in table.values():
        counts[key(value)] = counts.get(key(value), 0) + 1
    return next(k for k, v in sorted(table.items()) if counts[key(v)] == 1)


def test_new_alias_in_a_decorator_filled_registry_turns_red(inputs: dict[str, Any]) -> None:
    def plant(tables: dict[str, dict[str, str]]) -> None:
        tables["planted_registry"] = {"planted_l1": "l1"}

    assert _planted(inputs, "alias_tables", plant) == {"alias planted_registry[planted_l1] -> l1"}


def test_model_alias_registration_turns_red(inputs: dict[str, Any]) -> None:
    """``register_model(aliases=...)`` shape: the same metadata dict under a second key."""
    name = _unique_class({k: v["class"] for k, v in inputs["model_registry"].items()})
    meta = inputs["model_registry"][name]
    new = _planted(inputs, "model_registry", lambda t: t.__setitem__("planted_model", meta))
    owner = live.qualname(meta["class"])
    assert f"alias model_registry[planted_model] -> {name}" in new
    assert {
        f"m2o model_registry: {owner} <- planted_model",
        f"m2o model_registry: {owner} <- {name}",
    } <= new


def test_new_strategy_key_for_an_existing_class_turns_red(inputs: dict[str, Any]) -> None:
    paths = inputs["strategies"]
    name = _unique_class(paths)
    new = _planted(inputs, "strategies", lambda t: t.__setitem__("planted_strategy", paths[name]))
    assert any(e.startswith("m2o strategy: ") and e.endswith("<- planted_strategy") for e in new)
    assert any(e.endswith(f"<- {name}") for e in new)


def test_second_name_joining_an_existing_group_turns_red(
    inputs: dict[str, Any], tmp_path: Path
) -> None:
    """A baselined group does not absorb a new member: one more key on it is still new.

    The group is seeded here and baselined in a copy, so the plant does not depend on
    the committed baseline still carrying a group (#3923 removed the optimizer ones).
    """
    table, target = inputs["registries"]["optimizer"]
    member = _unique_class(table)
    seeded = dict(inputs, registries=dict(inputs["registries"]))
    seeded["registries"]["optimizer"] = ({**table, "seeded_opt": table[member]}, target)
    group = f"m2o optimizer: {live.qualname(table[member])}"
    baseline = tmp_path / "one_name_per_class.txt"
    baseline.write_text(
        BASELINE.read_text(encoding="utf-8") + f"{group} <- {member}\n{group} <- seeded_opt\n",
        encoding="utf-8",
    )
    assert ratchet.check(baseline, live.live_entries(seeded), "unused", update=False) == set()

    def plant(registries: dict[str, Any]) -> None:
        registries["optimizer"] = (
            {**registries["optimizer"][0], "planted_opt": table[member]},
            target,
        )

    assert _planted(seeded, "registries", plant, baseline) == {f"{group} <- planted_opt"}


def test_factory_class_diverging_from_model_registry_turns_red(inputs: dict[str, Any]) -> None:
    gens, models = inputs["generators"], inputs["model_registry"]
    name = next(k for k in sorted(gens) if k in models and gens[k] is models[k]["class"])
    new = _planted(inputs, "generators", lambda t: t.__setitem__(name, dict))
    assert new == {f"differs model_factory[{name}]: builtins.dict != {live.qualname(gens[name])}"}


def test_factory_only_and_registry_only_names_turn_red(inputs: dict[str, Any]) -> None:
    gen = next(iter(inputs["generators"].values()))
    assert "factory_only generator[planted_gen]" in _planted(
        inputs, "generators", lambda t: t.__setitem__("planted_gen", gen)
    )
    assert _planted(
        inputs, "model_registry", lambda t: t.__setitem__("planted_reg", {"class": dict})
    ) == {"registry_only [planted_reg]"}


def test_degradation_name_in_both_banks_turns_red(inputs: dict[str, Any]) -> None:
    table = inputs["registries"]["degradation"][0]
    name = next(n for n in sorted(table) if n not in inputs["native_degradations"])
    planted = dict(inputs, native_degradations=inputs["native_degradations"] | {name})
    after = ratchet.check(BASELINE, live.live_entries(planted), "unused", update=False)
    assert f"two_banks degradation[{name}]" in after


def test_an_empty_surface_fails_instead_of_measuring_zero(inputs: dict[str, Any]) -> None:
    def plant(registries: dict[str, Any]) -> None:
        registries["dataset"] = ({}, registries["dataset"][1])

    with pytest.raises(AssertionError, match="'dataset' is empty"):
        _planted(inputs, "registries", plant)


def test_the_unplanted_tree_matches_the_baseline(inputs: dict[str, Any]) -> None:
    """The plants above are differences over this; it must itself be green."""
    assert ratchet.check(BASELINE, live.live_entries(inputs), "unused", update=False) == set()
