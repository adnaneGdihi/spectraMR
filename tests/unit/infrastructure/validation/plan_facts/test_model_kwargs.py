"""The model_kwargs fact records each declared key's relocation record, claim and declaration."""

from __future__ import annotations

from types import SimpleNamespace as Ns

import pytest

from spectramr.infrastructure.builders.model_kwarg_claims import KeyClaims
from spectramr.infrastructure.validation.plan_facts import model_kwargs as mk
from spectramr.models.constructor_schema import Declaration


def test_an_arm_of_another_model_has_no_fact() -> None:
    assert mk.model_kwargs_fact(Ns(model=Ns(model_type="unet"))) is None


def test_an_unreadable_arm_is_recorded_not_raised() -> None:
    fact = mk.model_kwargs_fact(Ns(model=Ns(model_type="kspace_cold_diffusion")))
    assert fact is not None and fact.errors and not fact.keys


def test_each_key_keeps_its_record_claim_and_declaration(monkeypatch) -> None:
    gathered = {"b": KeyClaims(), "a": KeyClaims(ssot_owner="data.n")}
    monkeypatch.setattr(
        "spectramr.infrastructure.builders.model_kwarg_claims.settings_kwarg_claims",
        lambda s: gathered,
    )
    settings = Ns(model=Ns(model_type="kspace_cold_diffusion", model_kwargs={"a": 1, "b": 2}))
    monkeypatch.setattr(
        "spectramr.infrastructure.builders.model_field_judge.judge_model_field_contradictions",
        lambda s: {},
    )
    fact = mk.model_kwargs_fact(settings)
    assert not fact.errors
    claims = {k.key: k.claim for k in fact.keys}
    assert claims == {"a": "Claimed", "b": "Unclaimed"}


@pytest.mark.parametrize(
    ("claims", "contradicted", "want"),
    [
        (KeyClaims(), False, "Unclaimed"),
        (KeyClaims(ssot_owner="data.n"), False, "Claimed"),
        (KeyClaims(model_field=(False, "1")), False, "Claimed"),
        (KeyClaims(folded_into="x"), False, "Unclaimed"),
        (KeyClaims(model_field=(False, "1")), True, "Contradicted"),
    ],
)
def test_the_claim_of_a_key(monkeypatch, claims, contradicted, want) -> None:
    monkeypatch.setattr(
        "spectramr.infrastructure.builders.model_field_judge.judge_model_field_contradictions",
        lambda s: {"k": object()} if contradicted else {},
    )
    assert mk.key_claim(Ns(), "k", claims, Declaration.NAMED) == want
