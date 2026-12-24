"""The metric-transform fact reads the declarations through the resolver and keeps its answer."""

from __future__ import annotations

from types import SimpleNamespace as Ns

import pytest

from spectramr.infrastructure.validation.plan_facts.metric_transform import (
    metric_transform_fact,
    transform_ids,
)


def _settings(train=None, score=None, domain=None):
    return Ns(
        metrics=Ns(transform=train, domain=None),
        validation=Ns(scoring=Ns(output_transform=score, domain=domain)),
    )


def test_an_arm_declaring_neither_key_has_no_fact() -> None:
    assert metric_transform_fact(_settings()) is None


@pytest.mark.parametrize(
    ("train", "score", "outcome"),
    [
        (None, "IFFT_Magnitude", ("declared", "ifft_magnitude")),
        ("ifft_magnitude", "ifft_magnitude", ("declared", "ifft_magnitude")),
        ("none", None, ("default", None)),
        ("ifft_sense_adjoint", "ifft_magnitude", ("disagreed", None)),
        ("magnitude", None, ("disagreed", None)),
        (None, "fft", ("unknown", None)),
    ],
)
def test_the_outcome_is_the_strict_resolvers(train, score, outcome) -> None:
    fact = metric_transform_fact(_settings(train, score))
    assert fact is not None and fact.outcome == outcome
    assert (fact.training, fact.scoring, fact.default) == (train, score, None)


def test_suppression_is_read_beside_the_declarations() -> None:
    fact = metric_transform_fact(_settings(score="ifft_magnitude", domain="none"))
    assert fact.suppressed and fact.outcome == ("suppressed", None)


def test_the_ids_number_none_then_the_registered_names() -> None:
    assert transform_ids(("b", "a")) == {None: 0, "a": 1, "b": 2}
