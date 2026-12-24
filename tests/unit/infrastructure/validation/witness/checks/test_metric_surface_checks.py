"""The metric surface: a metrics.compute entry validation does not score is refused."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.infrastructure.validation.witness.checks import metric_surface_checks as msc
from spectramr.infrastructure.validation.witness.registry import Severity
from spectramr.models.capabilities import StrategyCapabilities


class _Base:
    @classmethod
    def validation_emits_rung_keys_only(cls, config) -> bool:
        return False


class _Plain(_Base):
    capabilities = StrategyCapabilities()

    def validation_step(self, batch):  # the computer path
        return self._score_validation_output(batch, batch)


class _ViaHelper(_Base):
    capabilities = StrategyCapabilities()

    def validation_step(self, batch):
        return self._grade(batch)

    def _grade(self, batch):
        return self._score_validation_output(batch, batch)


class _OwnKeys(_Base):
    """An override that writes its own key and never runs the computer."""

    capabilities = StrategyCapabilities(emitted_metrics=frozenset({"field_rmse"}))

    def validation_step(self, batch):
        return {"val_field_rmse": 0.0}


def _settings(scoring, compute, *, early=None, primary="psnr", cohort=False):
    """``cohort`` declares the k-space filling cohort's data and model."""
    dataset, model = ("m4raw", "kspace_cold_diffusion") if cohort else ("fastmri_brain", "unet")
    return SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(compute=scoring, primary=primary),
            cascade=SimpleNamespace(levels=None),
        ),
        metrics=MetricsConfigSchema(compute=list(compute)),
        early_stopping=SimpleNamespace(metric=early),
        data=SimpleNamespace(dataset_type=dataset),
        model=SimpleNamespace(model_type=model),
        workflow=SimpleNamespace(cohort="kspace_filling" if cohort else None),
    )


def _run(fn, settings, monkeypatch):
    monkeypatch.setattr(msc, "_resolve_strategy", lambda _s: _Plain)
    return fn(SimpleNamespace(settings=settings))


def test_the_gap_names_declared_and_extra_metrics() -> None:
    missing, extra, source = msc.metric_surface_gap(
        _settings(["psnr", "lpips"], ["psnr", "ssim"]), _Plain
    )
    assert missing == ["ssim"] and extra == ["lpips"] and source == "validation.scoring.compute"


def test_an_inherited_set_has_no_gap() -> None:
    assert msc.metric_surface_gap(_settings(None, ["psnr", "ssim"]), _Plain)[:2] == ([], [])


def _strict_exit(verdict) -> int:
    from spectramr.infrastructure.validation.config_health_checker import HealthCheckReport
    from spectramr.infrastructure.validation.strict_audit import audit_exit_code
    from spectramr.infrastructure.validation.witness.checks.legacy_adapters import (
        verdict_to_health_result,
    )

    report = HealthCheckReport(results=[verdict_to_health_result(verdict)])
    return audit_exit_code(report, strict=True)


_OMITTED = [
    (["psnr"], ["psnr", "ssim"]),  # scoring.compute omits a declared metric
    ([], ["psnr"]),  # an empty scoring list scores nothing that is declared
]


@pytest.mark.parametrize(("scoring", "compute"), _OMITTED)
def test_a_cohort_arm_whose_validation_omits_a_declared_metric_is_refused(
    monkeypatch, scoring, compute
) -> None:
    v = _run(msc.metrics_compute_is_scored, _settings(scoring, compute, cohort=True), monkeypatch)
    assert not v.passed and v.severity is Severity.ERROR
    assert "validation.scoring.compute omits" in v.message
    assert _strict_exit(v) == 2


@pytest.mark.parametrize(("scoring", "compute"), _OMITTED)
def test_a_non_cohort_arm_with_the_same_gap_audits_as_on_dev(monkeypatch, scoring, compute) -> None:
    """Cohort scope (#4090): outside the cohort the gap stays an INFO census, exit 0."""
    v = _run(msc.metrics_compute_is_scored, _settings(scoring, compute), monkeypatch)
    assert v.passed and v.severity is Severity.INFO and v.message.startswith("GAP")
    assert _strict_exit(v) == 0


@pytest.mark.parametrize(
    "scoring",
    [None, ["psnr", "ssim"], ["psnr", "ssim", "lpips"]],  # absent, equal, superset
)
def test_scoring_that_covers_metrics_compute_passes(monkeypatch, scoring) -> None:
    settings = _settings(scoring, ["psnr", "ssim"], cohort=True)
    v = _run(msc.metrics_compute_is_scored, settings, monkeypatch)
    assert v.passed and v.severity is Severity.INFO
    assert _strict_exit(v) == 0


def test_the_flag_path_gap_stays_a_census(monkeypatch) -> None:
    """Flag defaults (compute_mae) were never written by the arm; they are not refused."""
    settings = _settings(["psnr"], [], cohort=True)
    settings.metrics = MetricsConfigSchema(compute_psnr=True, compute_mae=True)
    v = _run(msc.metrics_compute_is_scored, settings, monkeypatch)
    assert v.passed and v.severity is Severity.INFO and v.message.startswith("GAP")


def test_a_strategy_that_skips_the_computer_is_not_refused(monkeypatch) -> None:
    monkeypatch.setattr(msc, "_resolve_strategy", lambda _s: _OwnKeys)
    settings = _settings(["psnr"], ["ssim"], cohort=True)
    v = msc.metrics_compute_is_scored(SimpleNamespace(settings=settings))
    assert v.passed and v.severity is Severity.INFO


@pytest.mark.parametrize("where", ["metrics", "scoring", "flag"])
def test_kspace_error_is_refused_on_a_cohort_arm_only(monkeypatch, where) -> None:
    def arm(cohort):
        scoring, compute = (["psnr"], ["psnr"])
        if where == "metrics":
            compute = ["psnr", "kspace_error"]
        elif where == "scoring":
            scoring = ["psnr", "kspace_error"]
        settings = _settings(scoring, compute if where != "flag" else [], cohort=cohort)
        if where == "flag":
            settings.metrics = MetricsConfigSchema(compute_psnr=True, compute_kspace_error=True)
        return settings

    v = _run(msc.metrics_compute_is_scored, arm(True), monkeypatch)
    assert not v.passed and v.severity is Severity.ERROR and _strict_exit(v) == 2
    assert "kspace_error_combined" in v.message and "kspace_error_per_coil" in v.message
    other = _run(msc.metrics_compute_is_scored, arm(False), monkeypatch)
    assert other.passed and _strict_exit(other) == 0


def test_a_selector_on_an_unscored_key_is_reported(monkeypatch) -> None:
    settings = _settings(["psnr"], ["psnr", "ssim"], early="val_ssim", primary="psnr")
    v = _run(msc.selectors_name_scored_keys, settings, monkeypatch)
    assert v.severity is Severity.INFO and "early_stopping.metric=val_ssim" in v.message


def test_selectors_on_scored_keys_pass(monkeypatch) -> None:
    settings = _settings(["psnr", "ssim"], ["psnr", "ssim"], early="val_ssim")
    v = _run(msc.selectors_name_scored_keys, settings, monkeypatch)
    assert v.message == "every selector names a scored key"


def test_a_mean_selector_on_a_strategy_without_rungs_is_reported(monkeypatch) -> None:
    """Planted: ``_mean`` is written only where validation emits rung keys."""
    settings = _settings(["psnr"], ["psnr"], early="val_psnr_mean")
    v = _run(msc.selectors_name_scored_keys, settings, monkeypatch)
    assert "early_stopping.metric=val_psnr_mean" in v.message


def test_an_override_that_skips_the_computer_scores_no_registry_metric() -> None:
    """Planted: the census used to count scoring.compute as scored here."""
    assert msc.validation_uses_metrics_computer(_Plain)
    assert not msc.validation_uses_metrics_computer(_OwnKeys)
    assert msc.validation_uses_metrics_computer(_ViaHelper), "a helper hop reaches the computer"
    missing, extra, _ = msc.metric_surface_gap(_settings(["psnr"], ["psnr"]), _OwnKeys)
    assert missing == ["psnr"] and extra == []


def test_a_selector_on_a_key_only_the_computer_would_write_is_reported(monkeypatch) -> None:
    settings = _settings(["psnr"], ["psnr"], early="val_psnr")
    monkeypatch.setattr(msc, "_resolve_strategy", lambda _s: _OwnKeys)
    v = msc.selectors_name_scored_keys(SimpleNamespace(settings=settings))
    assert "early_stopping.metric=val_psnr" in v.message


def test_a_refused_cohort_metric_set_is_reported_once(monkeypatch) -> None:
    settings = _settings(["psnr"], ["psnr", "kspace_error"], cohort=True)
    v = _run(msc.selectors_name_scored_keys, settings, monkeypatch)
    assert v.passed and v.severity is Severity.INFO and v.message.startswith("UNVERIFIED")
