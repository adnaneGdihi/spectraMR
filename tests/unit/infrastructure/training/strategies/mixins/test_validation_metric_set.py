"""One owner decides the validation metric set; the metrics computer is built from it."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.config.schemas.metrics import MetricsConfigSchema
from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
    scoring_compute_names,
    training_metric_names,
    validation_metric_set,
)
from spectramr.models.capabilities import StrategyCapabilities


class _Emits:
    capabilities = StrategyCapabilities(emitted_metrics=frozenset({"field_mse"}))


class _Plain:
    capabilities = StrategyCapabilities()


def _config(scoring_compute, compute=("psnr", "ssim", "mae")):
    return SimpleNamespace(
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=scoring_compute)),
        metrics=MetricsConfigSchema(compute=list(compute)),
    )


def test_scoring_compute_wins_and_keeps_only_its_registry_part() -> None:
    chosen = validation_metric_set(_config(["psnr", "field_mse"]), _Emits)
    assert chosen.registry == ("psnr",) and chosen.source == "validation.scoring.compute"


def test_without_scoring_compute_the_metrics_block_decides() -> None:
    chosen = validation_metric_set(_config(None), _Plain)
    assert chosen.registry == ("psnr", "ssim", "mae") and chosen.source == "metrics"


def test_an_empty_scoring_list_scores_no_registry_metric() -> None:
    assert validation_metric_set(_config([]), _Plain).registry == ()


def test_the_dict_form_keeps_only_enabled_entries() -> None:
    """A metric switched off in the dict form used to be scored: list(dict) took every key."""
    assert scoring_compute_names({"psnr": True, "ssim": False}) == ["psnr"]
    assert validation_metric_set(_config({"psnr": True, "ssim": False}), _Plain).registry == (
        "psnr",
    )


def test_no_metrics_block_raises_instead_of_inventing_a_default() -> None:
    """There used to be two more defaults for this case; the schema now forbids it."""
    import pytest

    with pytest.raises(TypeError):
        validation_metric_set(SimpleNamespace(validation=None, metrics=None), _Plain)


class _RungKeysOnly:
    capabilities = StrategyCapabilities(
        emitted_metrics=frozenset({"val_empirical_coverage_2x", "val_ensemble_std"})
    )

    @classmethod
    def validation_emits_rung_keys_only(cls, config) -> bool:
        return True


def test_a_declared_rung_suffixed_key_is_not_expanded_again() -> None:
    """Planted: a declared ``val_empirical_coverage_2x`` came back as ``_2x_2x`` and ``_2x_mean``."""
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        emitted_validation_keys,
    )

    config = _config(["psnr"])
    config.validation.cascade = SimpleNamespace(levels=[2, 8])
    keys = emitted_validation_keys(config, _RungKeysOnly)
    assert "val_empirical_coverage_2x" in keys
    assert not [k for k in keys if "_2x_2x" in k or "_2x_8x" in k or "_2x_mean" in k]
    assert {"val_ensemble_std_2x", "val_ensemble_std_8x", "val_ensemble_std_mean"} <= keys
    assert {"val_psnr_2x", "val_psnr_8x", "val_psnr_mean"} <= keys


def test_a_training_step_scores_no_metric_of_a_context_and_the_csv_has_no_column_for_it() -> None:
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
    from spectramr.pipelines.training.loop.csv_columns import _csv_metric_names

    names = ["psnr", "eta_null", "ssim", "csoe"]
    assert training_metric_names(names) == ["psnr", "ssim"]
    # Takes a context but needs none of its fields: finite from prediction and target alone.
    assert training_metric_names(["band_cross_power_low"]) == ["band_cross_power_low"]

    class _Host(MetricsMixin):
        device = "cpu"

    host = _Host()
    host.config = SimpleNamespace(metrics=MetricsConfigSchema(compute=names))
    assert sorted(host.training_metrics_computer.get_metric_names()) == ["psnr", "ssim"]
    assert _csv_metric_names(host.config.metrics.model_dump()) == {"psnr", "ssim"}
    assert validation_metric_set(_config(None, names), _Plain).registry == tuple(names)
