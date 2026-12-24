"""The ``PLAN.bend`` part registry: each intent owns one model, and no defect renders as a pass."""

from __future__ import annotations

import hashlib
import importlib
import re
from dataclasses import replace
from pathlib import Path

import pytest

from spectramr.infrastructure.validation.plan_facts import intents, plan_parts
from spectramr.infrastructure.validation.plan_facts.intents import INTENTS
from spectramr.infrastructure.validation.plan_facts.plan_bend import (
    MODELS,
    MODELS_ROOT,
    render_plan,
)
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    PLAN_PARTS,
    PlanPart,
    Theorem,
    Unverified,
    foreign_aliases,
    plan_part,
    render_parts,
)
from tests.unit.infrastructure.validation.plan_facts.plan_cases import (
    PLANTED,
    PLANTED_INPUTS,
    clean,
)

#: sha256 of the plan the single-module renderer wrote before the registry (e98b29dd91).
_BEFORE_REGISTRY = {
    "clean": "2f0ae06be4a8ebbf16db94534b49c0c25ceea866d4ac1e23a2f5060455642f6a",
    "strategy_resolves_to_declared": "eef01568520ff7246d2792db68b9c9a2b8a833975e3ede7be39df5f6bbbdfe8e",
    "declared_losses_reach": "4accea5976d023fd50b975a7fed3aabba17687a11e7e0e79f6ebfd7623fa09e2",
    "declared_metrics_measured": "1214720d58aca27bd8a5221f50f037d93ed555baebc3f900a0b80019a2acba4e",
    "a_training_mode_naming_another_class": (
        "a4af4e325f0a7ccdb8bde575168fadfb375d58f32b89576de43b6f6ea2f519d1"
    ),
    "one_metric_under_two_spellings": (
        "2e365b9d0f08155c0e41db224d3f0d14a3f72d4ff9f26bc59a2c00e834a37a2f"
    ),
}


def _case(name: str):
    if name == "clean":
        return clean()
    if name in PLANTED:
        return PLANTED[name](clean())
    return PLANTED_INPUTS[name][1](clean())


@pytest.mark.parametrize("case", sorted(_BEFORE_REGISTRY))
def test_the_registry_renders_the_plan_byte_for_byte_as_before(case: str) -> None:
    # Intents registered after the registry are omitted, so the original ones are compared.
    text = render_plan(replace(_case(case), coil_basis=None, seat=None))[0]
    assert hashlib.sha256(text.encode()).hexdigest() == _BEFORE_REGISTRY[case], text


def test_the_intents_are_registered_in_order() -> None:
    assert (
        list(PLAN_PARTS)
        == list(INTENTS)
        == [
            "strategy_resolves_to_declared",
            "declared_losses_reach",
            "declared_metrics_measured",
            "noise_basis_matches_served_coils",
            "network_units_inverted_once_before_dc",
            "declared_dc_method_is_built_in_its_noise_basis",
            "declared_mask_family_is_built",
            "coil_maps_read_only_the_guaranteed_core",
            "output_domain_decided_by_declaration",
            "metric_transform_is_the_declared_one",
            "declared_attention_is_built",
            "declared_model_kwargs_reach_the_constructor",
        ]
    )


def test_every_intent_module_is_listed_and_registers_its_own_name() -> None:
    modules = {p.stem for p in Path(intents.__file__).parent.glob("*.py")} - {"__init__"}
    assert modules == set(INTENTS)
    for name in INTENTS:
        assert name == importlib.import_module(f"{intents.__name__}.{name}").NAME


@pytest.mark.parametrize("name", sorted(PLAN_PARTS))
def test_every_part_has_a_model_file(name: str) -> None:
    part = PLAN_PARTS[name]
    assert (MODELS_ROOT / part.model_rel).is_file(), part.model_rel


def test_models_is_derived_from_the_registry() -> None:
    assert {p.alias: p.model_rel for p in PLAN_PARTS.values()} == MODELS


def test_no_registered_theorem_reaches_another_parts_model() -> None:
    for part, rendered in render_parts(clean()):
        assert isinstance(rendered, Theorem), rendered
        assert foreign_aliases(part, rendered) == set(), part.name


def test_prelude_helpers_do_not_collide_in_the_batch_file() -> None:
    defs = [
        d
        for _, t in render_parts(clean())
        for d in re.findall(r"^def (\w+)\(", t.prelude, re.M)  # type: ignore[union-attr]
    ]
    assert len(defs) == len(set(defs)) and set(defs).isdisjoint(PLAN_PARTS)


@pytest.fixture
def planted(monkeypatch):
    """Register a temporary part for one test; the registry is restored afterwards."""

    def add(name: str, alias: str, render) -> PlanPart:
        part = PlanPart(name, alias, "contribute/loss_lists/model.bend", render)
        monkeypatch.setitem(PLAN_PARTS, name, part)
        return part

    return add


def _outcome(name: str):
    return {p.name: r for p, r in render_parts(clean())}.get(name, "omitted")


def test_a_theorem_reaching_a_model_it_does_not_own_is_unverified(planted) -> None:
    # Planted: a part owning X whose claim calls the metric-selection model MS.
    claim = "measured(MS.select([], []))"
    planted("planted_foreign", "X", lambda f, i: Theorem("planted_foreign", claim, ""))
    out = _outcome("planted_foreign")
    assert isinstance(out, Unverified) and "MS" in out.why
    assert "planted_foreign" in render_plan(clean())[1]
    assert "def planted_foreign()" not in render_plan(clean())[0]


def test_base_names_are_not_read_as_foreign_models() -> None:
    part = PLAN_PARTS["strategy_resolves_to_declared"]
    theorem = Theorem(part.name, "U32.is_eq(S.x, Bool.and(a, b))", "")
    assert foreign_aliases(part, theorem) == set()


def test_a_part_returning_none_is_omitted_not_passed(planted) -> None:
    planted("planted_inapplicable", "Y", lambda f, i: None)
    assert _outcome("planted_inapplicable") == "omitted"
    text, unverified = render_plan(clean())
    assert "planted_inapplicable" not in text and "planted_inapplicable" not in unverified


@pytest.mark.parametrize(
    "render",
    [
        lambda f, i: 1 / 0,
        lambda f, i: Theorem("another_intent", "True{}", ""),
        lambda f, i: "True{}",
    ],
    ids=["raises", "wrong_intent", "not_a_theorem"],
)
def test_a_defective_renderer_is_unverified(planted, render) -> None:
    planted("planted_defect", "Z", render)
    out = _outcome("planted_defect")
    assert isinstance(out, Unverified) and out.why


@pytest.mark.parametrize("field", ["strategy", "losses", "metrics"])
def test_a_missing_fact_is_unverified_not_passed(field: str) -> None:
    facts = replace(clean(), **{field: None})
    outcomes = [r for _, r in render_parts(facts) if isinstance(r, Unverified)]
    assert len(outcomes) == 1 and "no" in outcomes[0].why


def test_registering_a_name_or_alias_twice_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(plan_parts, "PLAN_PARTS", dict(PLAN_PARTS))
    with pytest.raises(ValueError, match="twice"):
        plan_part("declared_losses_reach", alias="Q", model="m")(lambda f, i: None)
    with pytest.raises(ValueError, match="alias"):
        plan_part("a_new_intent", alias="L", model="m")(lambda f, i: None)
