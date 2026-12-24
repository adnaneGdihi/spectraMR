"""The output-domain fact reads the decision's inputs and keeps the decision beside them."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.utils.domain_inference import resolve_output_domain
from spectramr.infrastructure.validation.plan_facts.output_domain import (
    output_domain_fact,
    registration_of,
)


@pytest.fixture(scope="module", autouse=True)
def _registry() -> None:
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()


def _config(model_type: str, target=None, loss=None) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, target_domain=target),
        data=SimpleNamespace(dataset_type="kspace"),
        physics=None,
        losses=SimpleNamespace(policy=SimpleNamespace(output_domain=loss)),
    )


@pytest.mark.parametrize(
    ("model_type", "registration"),
    [
        ("kspace_cold_diffusion", "kspace"),
        ("configurable_unet", "image"),
        ("hermitian_fno", "ambiguous"),
        ("no_such_model", "absent"),
        ("", "absent"),
    ],
)
def test_the_registration_is_classified_as_the_decision_reads_it(model_type, registration) -> None:
    assert registration_of(model_type) == registration


def test_the_fact_keeps_the_owners_answer_and_the_unread_loss_domain() -> None:
    config = _config("kspace_cold_diffusion", loss="image")
    fact = output_domain_fact(config)
    decision = resolve_output_domain(config)
    assert (
        (fact.domain, fact.tier, fact.declared)
        == ("kspace", 2, True)
        == (
            decision.domain,
            decision.tier,
            decision.declared,
        )
    )
    assert (fact.listed_kspace, fact.loader_serves_kspace, fact.loss_domain) == (
        True,
        True,
        "image",
    )


def test_a_refusal_is_recorded_not_raised() -> None:
    fact = output_domain_fact(_config("kspace_cold_diffusion", target="complex"))
    assert (fact.domain, fact.tier, fact.declared) == (None, None, None)
    assert "is not an output domain" in fact.refusal and fact.errors == ()
