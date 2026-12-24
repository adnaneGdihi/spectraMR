"""``validation_metric_names_resolve``: a selector resolves exactly as the runtime resolves it.

One planted violation per shape the witness once passed and the runtime never fires: a metric
registered but not scored, a rung or mean suffix on a strategy that emits none, a bare monitor on
a rung-only strategy, and an unprefixed spelling (which the ``val_`` namespace now resolves).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import spectramr.core.metrics  # noqa: F401  (registers the metrics)
from spectramr.core.metrics.validation_names import UNIVERSAL_VALIDATION_KEYS
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.infrastructure.validation.witness.checks import validation_metric_checks as vmc
from spectramr.infrastructure.validation.witness.registry import Severity, get_witness_registry
from spectramr.infrastructure.validation.witness.subject import WitnessSubject
from spectramr.models.capabilities import StrategyCapabilities

_U = UNIVERSAL_VALIDATION_KEYS


class _Bare(MetricsMixin):
    capabilities = StrategyCapabilities()

    @classmethod
    def validation_emits_rung_keys_only(cls, config) -> bool:
        return False


class _Rungs(MetricsMixin):
    capabilities = StrategyCapabilities()

    @classmethod
    def validation_emits_rung_keys_only(cls, config) -> bool:
        return True


class _Declaring(_Bare):
    capabilities = StrategyCapabilities(emitted_metrics=frozenset({"val_field_mse"}))

    def validation_step(self, batch):
        return {"val_field_mse": 0.0}


def _settings(compute=("psnr", "ssim"), best=None, early=None, levels=None):
    return SimpleNamespace(
        metrics=SimpleNamespace(compute=list(compute), best_metric_name=best),
        validation=SimpleNamespace(scoring=None, cascade=SimpleNamespace(levels=levels)),
        undersampling=None,
        early_stopping=SimpleNamespace(metric=early),
    )


def _verdict(settings, cls, monkeypatch):
    monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", lambda _f, _s: cls)
    return vmc.validation_metric_names_resolve(WitnessSubject.for_audit(None, settings))


# --- the predicate: the runtime's own resolver ----------------------------------


def test_names_resolve_through_the_val_namespace_both_ways() -> None:
    keys = frozenset({"val_psnr", "ssim"})
    assert vmc.unresolved_metric_names(["psnr", "val_psnr", "val_ssim", "ssim"], keys) == []


def test_a_selector_no_path_produces_is_unresolved() -> None:
    """The planted violation: exp_vf_22 once selected on val_nmse and never early-stopped."""
    assert vmc.unresolved_metric_names(["val_nmse"], frozenset({"val_psnr"})) == ["val_nmse"]


def test_a_rung_suffix_is_neither_added_nor_stripped() -> None:
    assert vmc.unresolved_metric_names(["val_psnr_2x"], frozenset({"val_psnr"})) == ["val_psnr_2x"]
    assert vmc.unresolved_metric_names(["val_psnr"], frozenset({"val_psnr_2x"})) == ["val_psnr"]


# --- the witness, one planted violation per shape -------------------------------


def test_a_registered_metric_that_is_not_scored_is_an_error(monkeypatch) -> None:
    """``hfen`` is registered but not in ``metrics.compute``, so validation never writes it."""
    verdict = _verdict(_settings(best="val_hfen"), _Bare, monkeypatch)
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert "val_hfen" in verdict.message


@pytest.mark.parametrize("name", ["val_psnr_2x", "val_psnr_4x", "val_psnr_mean"])
def test_a_rung_or_mean_selector_on_a_strategy_without_rungs_is_an_error(name, monkeypatch) -> None:
    verdict = _verdict(_settings(best=name), _Bare, monkeypatch)
    assert verdict.passed is False and name in verdict.message


def test_a_bare_selector_on_a_rung_only_strategy_is_an_error(monkeypatch) -> None:
    verdict = _verdict(_settings(best="val_psnr", levels=[2, 8]), _Rungs, monkeypatch)
    assert verdict.passed is False and "val_psnr" in verdict.message


def test_rung_and_mean_selectors_resolve_on_a_rung_only_strategy(monkeypatch) -> None:
    settings = _settings(best="val_psnr_2x", early="val_ssim_mean", levels=[2, 8])
    assert _verdict(settings, _Rungs, monkeypatch).passed is True


def test_a_rung_outside_the_ladder_is_an_error(monkeypatch) -> None:
    verdict = _verdict(_settings(best="val_psnr_4x", levels=[2, 8]), _Rungs, monkeypatch)
    assert verdict.passed is False


@pytest.mark.parametrize("name", ["psnr", "val_psnr"])
def test_a_scored_metric_resolves_in_either_namespace(name, monkeypatch) -> None:
    assert _verdict(_settings(best=name), _Bare, monkeypatch).passed is True


def test_a_declared_emitted_key_resolves(monkeypatch) -> None:
    verdict = _verdict(_settings(best="val_field_mse"), _Declaring, monkeypatch)
    assert verdict.passed is True and verdict.severity is Severity.ERROR


def test_val_loss_resolves_on_the_metrics_mixin_path(monkeypatch) -> None:
    """Both default paths write ``val_loss``; ``val_mse`` is still unowned when not computed."""
    verdict = _verdict(_settings(compute=["psnr"], early="val_loss"), _Bare, monkeypatch)
    assert verdict.passed is True and "UNVERIFIED" not in verdict.message
    verdict = _verdict(_settings(compute=["psnr"], early="val_mse"), _Bare, monkeypatch)
    assert verdict.passed is False and "val_mse" in verdict.message


def test_silent_strategy_is_reported_unverified_not_failed(monkeypatch) -> None:
    """A strategy that declares nothing and overrides validation may write any key."""

    class _Silent:
        capabilities = StrategyCapabilities()

        @classmethod
        def validation_emits_rung_keys_only(cls, config) -> bool:
            return False

        def validation_step(self, batch):
            return {}

    verdict = _verdict(_settings(best="val_crlb_objective"), _Silent, monkeypatch)
    assert verdict.passed is True and verdict.severity is Severity.INFO
    assert verdict.message.startswith("UNVERIFIED")


def test_compute_entries_are_left_to_the_health_check(monkeypatch) -> None:
    """#2819: ``check_metric_names_are_registered`` owns the compute list."""
    verdict = _verdict(_settings(compute=["psnr_4x", "field_typo"]), _Bare, monkeypatch)
    assert verdict.passed is True
    assert verdict.message == "no checkpoint selector declared"


def test_an_unresolvable_strategy_keeps_the_exemption(monkeypatch) -> None:
    def _boom(_f, _s):
        raise KeyError("no such training_mode")

    monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", _boom)
    assert vmc.validation_written_keys(object()) == (_U, False, "unresolved")


def test_the_qmri_strategy_declares_the_keys_its_arms_name() -> None:
    """Pins the declaration the 10 vf qMRI arms rely on, at its source."""
    from spectramr.infrastructure.training.strategies.multi_acquisition_strategy import (
        ConcreteMultiAcquisitionStrategy,
    )

    emitted = ConcreteMultiAcquisitionStrategy.capabilities.emitted_metrics
    assert {"val_field_mse", "val_field_bias", "val_field_abs_bias", "val_field_mae"} <= emitted


def test_witness_is_registered_after_discovery() -> None:
    import spectramr.infrastructure.validation.witness  # noqa: F401

    assert get_witness_registry().get("validation_metric_names_resolve") is not None


def test_owners_come_from_the_resolved_strategy_class(monkeypatch) -> None:
    monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", lambda _f, _s: _Declaring)
    declared, universal, name = vmc.validation_owners_for(object())
    assert (declared, name) == (frozenset({"val_field_mse"}), "_Declaring")
    assert universal == _U
