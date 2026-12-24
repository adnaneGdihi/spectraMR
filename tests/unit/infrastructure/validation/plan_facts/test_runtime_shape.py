"""The schedule and domain facts are their owners' answers, and a refusal is recorded."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.scheduler_resolution import resolved_schedule_record
from spectramr.infrastructure.training.utils.domain_inference import resolve_output_domain
from spectramr.infrastructure.validation.plan_facts.runtime_shape import domain_fact, schedule_fact
from spectramr.infrastructure.validation.plan_facts.strategy import strategy_fact

ARMS = Path(__file__).resolve().parents[5] / "experiments/inprogress"
REAL = (
    "self_supervised/ssdu_m4raw_r4.yaml",
    "diffusion/baseline_m4raw_ddpm_rss.yaml",
    "n2n/n2n_a_r2r_single_ex_m4raw.yaml",
    "gans/beta_vae_gan.yaml",
    "promoted/exp_promoted_stochastic_interpolants.yaml",
)


@pytest.fixture(scope="module", params=REAL)
def settings(request) -> TrainingSettings:
    return TrainingSettings.from_yaml(ARMS / request.param)


def test_the_schedule_is_the_record_the_run_stamps(settings) -> None:
    fact = schedule_fact(settings)
    assert fact.unresolved is None and fact.record == resolved_schedule_record(settings)


def test_the_domain_is_the_cascade_answer_and_the_paradigm_the_class_declaration(settings) -> None:
    _, cls = strategy_fact(settings)
    fact = domain_fact(settings, cls)
    decision = resolve_output_domain(settings)
    assert (fact.output_domain, fact.tier, fact.declared) == (
        decision.domain,
        decision.tier,
        decision.declared,
    )
    assert cls is not None and fact.paradigm == cls.resolve_paradigm(settings)
    assert fact.paradigm is not None and fact.errors == ()


def test_an_unresolvable_scheduler_is_recorded_not_raised(ssdu_settings, monkeypatch) -> None:
    import spectramr.infrastructure.training.scheduler_resolution as sr
    from spectramr.domain.exceptions import ConfigurationError

    def refuse(_config):
        raise ConfigurationError("planted")

    monkeypatch.setattr(sr, "resolved_schedule_record", refuse)
    fact = schedule_fact(ssdu_settings)
    assert fact.record is None and fact.unresolved == "planted"


def test_no_strategy_class_leaves_the_paradigm_unknown(ssdu_settings) -> None:
    fact = domain_fact(ssdu_settings, None)
    assert fact.paradigm is None and "paradigm" in dict(fact.errors)
    assert fact.output_domain is not None


def test_a_class_declaring_no_paradigm_is_recorded_as_none(ssdu_settings) -> None:
    undeclared = type("Undeclared", (), {"resolve_paradigm": classmethod(lambda cls, c: None)})
    fact = domain_fact(ssdu_settings, undeclared)
    assert fact.paradigm is None and fact.errors == ()


def test_a_planted_declaration_moves_the_domain(ssdu_settings) -> None:
    model = ssdu_settings.model.model_copy(update={"target_domain": "kspace"})
    fact = domain_fact(ssdu_settings.model_copy(update={"model": model}), None)
    assert (fact.output_domain, fact.tier, fact.declared) == ("kspace", 1, True)
