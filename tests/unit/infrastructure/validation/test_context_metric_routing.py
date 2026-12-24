"""A context metric configured on a strategy that never supplies its context is refused (#2703).

Each case plants one strategy x metric pair and asserts the verdict; the routed twins prove
the check does not refuse everything.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.validation.context_metric_routing import (
    configured_metric_names,
    unrouted_context_metrics,
)


def test_a_sense_metric_on_the_gan_strategy_is_refused() -> None:
    """Planted: gan's own validation_step never builds the coil-map context."""
    assert unrouted_context_metrics(GANTrainingStrategy, ["psnr", "sense_psnr"]) == ["sense_psnr"]


def test_the_shared_validation_path_routes_the_sense_metrics() -> None:
    assert (
        unrouted_context_metrics(ReconstructionTrainingStrategy, ["sense_psnr", "sense_ssim"]) == []
    )


def test_the_shared_path_routes_the_round_trip_metric() -> None:
    """``fmrs`` needs a reconstructor and the mask; the shared path supplies both."""
    assert unrouted_context_metrics(ReconstructionTrainingStrategy, ["fmrs"]) == []


def test_the_shared_path_still_refuses_a_metric_whose_needs_it_cannot_fill(monkeypatch) -> None:
    """Planted: with the reconstructor withdrawn from the supplied fields, ``fmrs`` is unrouted."""
    from spectramr.infrastructure.training.strategies.mixins import model_validation

    monkeypatch.setattr(
        model_validation, "SUPPLIED_FIELDS", model_validation.SUPPLIED_FIELDS - {"reconstructor"}
    )
    assert unrouted_context_metrics(ReconstructionTrainingStrategy, ["fmrs"]) == ["fmrs"]


def test_the_shared_path_routes_the_held_out_line_metric() -> None:
    assert unrouted_context_metrics(ReconstructionTrainingStrategy, ["unacquired_bin_nrmse"]) == []


def test_diffusion_routes_its_trust_functionals_and_nothing_else() -> None:
    assert unrouted_context_metrics(DiffusionTrainingStrategy, ["ndcr", "nse_hall"]) == []
    assert unrouted_context_metrics(DiffusionTrainingStrategy, ["sense_psnr"]) == ["sense_psnr"]


def test_plain_metrics_are_never_flagged() -> None:
    assert unrouted_context_metrics(GANTrainingStrategy, ["psnr", "ssim", "hfen"]) == []


def test_a_class_with_no_routing_declaration_routes_nothing() -> None:
    class _Bare:
        pass

    assert unrouted_context_metrics(_Bare, ["sense_psnr"]) == ["sense_psnr"]


def test_the_names_come_from_the_scoring_block() -> None:
    config = SimpleNamespace(
        validation=SimpleNamespace(
            scoring=SimpleNamespace(compute=["psnr", SimpleNamespace(name="sense_psnr")])
        )
    )
    assert configured_metric_names(config) == ["psnr", "sense_psnr"]
    assert configured_metric_names(SimpleNamespace(validation=None)) == []


def _checker():
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    return ConfigHealthChecker.__new__(ConfigHealthChecker)


def _config(mode: str, metrics: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        training=SimpleNamespace(strategy_class=None, training_mode=mode),
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=metrics)),
    )


def test_the_audit_refuses_a_sense_metric_on_a_gan_arm() -> None:
    result = _checker().check_context_metrics_routed(_config("gan", ["psnr", "sense_psnr"]))
    assert not result.passed and result.severity == "error"
    assert "GANTrainingStrategy" in result.message and "sense_psnr" in result.message


def test_the_audit_passes_the_same_metric_on_a_reconstruction_arm() -> None:
    result = _checker().check_context_metrics_routed(_config("reconstruction", ["sense_psnr"]))
    assert result.passed


def test_g_factor_declares_the_maps_and_the_rate_it_reads() -> None:
    from spectramr.core.metrics.registry import MetricsRegistry

    assert set(MetricsRegistry.needs("g_factor")) == {"coil_maps", "acceleration"}


def test_g_factor_is_routed_only_where_maps_and_rate_are_supplied() -> None:
    """vf_admm hands both; the shared path has maps but no rate; gan has neither."""
    from spectramr.infrastructure.training.strategies.vf_admm_strategy import (
        ConcreteVFADMMStrategy,
    )

    assert unrouted_context_metrics(ConcreteVFADMMStrategy, ["psnr", "GFactor"]) == []
    assert unrouted_context_metrics(ConcreteVFADMMStrategy, ["sense_psnr"]) == ["sense_psnr"]
    assert unrouted_context_metrics(ReconstructionTrainingStrategy, ["g_factor"]) == ["g_factor"]
    assert unrouted_context_metrics(GANTrainingStrategy, ["g_factor"]) == ["g_factor"]


def test_the_audit_refuses_g_factor_where_no_rate_reaches_it() -> None:
    result = _checker().check_context_metrics_routed(_config("reconstruction", ["g_factor"]))
    assert not result.passed and result.severity == "error"
    assert "g_factor (needs acceleration, coil_maps; missing acceleration)" in result.message


def test_the_audit_passes_g_factor_on_a_vf_admm_arm() -> None:
    assert _checker().check_context_metrics_routed(_config("vf_admm", ["g_factor"])).passed


def test_sense_magnitude_on_the_gan_strategy_is_refused() -> None:
    """Planted: gan's validation_step calls the metric transform without the batch."""
    from spectramr.infrastructure.validation.context_metric_routing import (
        unrouted_output_transform,
    )

    assert unrouted_output_transform(GANTrainingStrategy, "sense_magnitude") == "sense_magnitude"
    assert (
        unrouted_output_transform(DiffusionTrainingStrategy, "sense_magnitude") == "sense_magnitude"
    )


def test_a_diffusion_strategy_that_hands_over_the_batch_is_routed() -> None:
    """Ambient's own validation step passes the batch; its parent's does not."""
    from spectramr.infrastructure.training.strategies.ambient_diffusion_strategy import (
        AmbientDiffusionStrategy,
    )
    from spectramr.infrastructure.validation.context_metric_routing import (
        unrouted_output_transform,
    )

    name = "sense_weighted_magnitude"
    assert unrouted_output_transform(AmbientDiffusionStrategy, name) is None
    assert unrouted_output_transform(DiffusionTrainingStrategy, name) == name
    assert unrouted_output_transform(GANTrainingStrategy, name) == name


def test_sense_magnitude_on_the_shared_validation_path_is_routed() -> None:
    from spectramr.infrastructure.validation.context_metric_routing import (
        unrouted_output_transform,
    )

    assert unrouted_output_transform(ReconstructionTrainingStrategy, "sense_magnitude") is None


@pytest.mark.parametrize("transform", [None, "magnitude", "ifft_magnitude", "ifft_sense_adjoint"])
def test_transforms_that_need_no_batch_maps_are_never_flagged(transform) -> None:
    from spectramr.infrastructure.validation.context_metric_routing import (
        unrouted_output_transform,
    )

    assert unrouted_output_transform(GANTrainingStrategy, transform) is None


def test_the_output_transform_is_read_from_the_scoring_block() -> None:
    from spectramr.infrastructure.validation.context_metric_routing import (
        configured_output_transform,
    )

    config = SimpleNamespace(
        validation=SimpleNamespace(scoring=SimpleNamespace(output_transform="sense_magnitude"))
    )
    assert configured_output_transform(config) == "sense_magnitude"
    assert configured_output_transform(SimpleNamespace(validation=None)) is None


def test_a_suppressed_transform_is_not_configured() -> None:
    """``domain: none`` switches the transform off, so no batch maps are needed (C7 owner)."""
    from spectramr.infrastructure.validation.context_metric_routing import (
        configured_output_transform,
    )

    scoring = SimpleNamespace(output_transform="sense_magnitude", domain="none")
    assert (
        configured_output_transform(SimpleNamespace(validation=SimpleNamespace(scoring=scoring)))
        is None
    )


def test_the_audit_refuses_the_transform_on_a_gan_arm() -> None:
    config = _config("gan", ["psnr"])
    config.validation.scoring.output_transform = "sense_magnitude"
    result = _checker().check_context_metrics_routed(config)
    assert not result.passed and "sense_magnitude" in result.message
    assert "validation.scoring.output_transform" in result.yaml_keys


def test_the_audit_is_registered_in_the_run() -> None:
    import inspect

    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    assert "self.check_context_metrics_routed(config)" in inspect.getsource(
        ConfigHealthChecker.run_all_checks
    )


# --- Fatal gate plants: one per selection shape, context field and strategy shape. ---


def _metrics_block_config(mode: str, **metrics: object) -> SimpleNamespace:
    """No ``validation.scoring.compute``: validation scores the ``metrics`` block instead."""
    from spectramr.config.schemas.metrics import MetricsConfigSchema

    return SimpleNamespace(
        training=SimpleNamespace(strategy_class=None, training_mode=mode),
        validation=SimpleNamespace(scoring=SimpleNamespace(compute=None)),
        metrics=MetricsConfigSchema(**metrics),
    )


def _verdict(config: SimpleNamespace):
    return _checker().check_context_metrics_routed(config)


def test_the_routing_check_is_fatal() -> None:
    from spectramr.infrastructure.validation.config_health_checker import FATAL_HEALTH_CHECKS

    assert "context_metrics_routed" in FATAL_HEALTH_CHECKS


def test_a_metric_selected_through_metrics_compute_is_refused() -> None:
    """Planted: the check used to read only ``validation.scoring.compute``."""
    result = _verdict(_metrics_block_config("gan", compute=["psnr", "sense_psnr"]))
    assert not result.passed and result.severity == "error"
    assert "sense_psnr" in result.message and "metrics.compute" in result.yaml_keys


def test_a_metric_selected_through_a_compute_flag_is_refused() -> None:
    """Planted: ``compute_vnr`` selects ``vnr``, whose masks no validation path supplies."""
    from spectramr.core.metrics.registry import MetricsRegistry

    assert set(MetricsRegistry.needs("vnr")) == {"foreground_mask", "static_mask"}
    result = _verdict(_metrics_block_config("reconstruction", compute_vnr=True))
    assert not result.passed and "vnr (needs foreground_mask, static_mask" in result.message


def test_a_metric_selected_through_the_dict_form_is_refused() -> None:
    result = _verdict(_config("gan", {"psnr": True, "sense_psnr": True}))  # type: ignore[arg-type]
    assert not result.passed and "sense_psnr" in result.message


def test_a_disabled_dict_entry_is_not_refused() -> None:
    assert _verdict(_config("gan", {"psnr": True, "sense_psnr": False})).passed  # type: ignore[arg-type]


def test_metrics_compute_is_ignored_when_scoring_compute_is_set() -> None:
    """Compliant: validation scores ``scoring.compute`` alone, so ``metrics.compute`` is not read."""
    config = _metrics_block_config("gan", compute=["sense_psnr"])
    config.validation.scoring.compute = ["psnr"]
    assert _verdict(config).passed


@pytest.mark.parametrize(
    ("field", "metric"),
    [
        ("coil_maps", "sense_psnr"),
        ("mask", "acquired_bin_nrmse"),
        ("y_kspace", "band_input_cross_power_mid"),
    ],
)
def test_each_supplied_field_is_refused_off_the_shared_path_and_passed_on_it(
    field: str, metric: str
) -> None:
    """Planted per field: gan supplies none of them; the shared path supplies each."""
    from spectramr.core.metrics.registry import MetricsRegistry

    assert MetricsRegistry.needs(metric) == (field,)
    refused = _verdict(_config("gan", ["psnr", metric]))
    assert not refused.passed
    assert f"{metric} (needs {field}; missing {field})" in refused.message
    assert "any strategy on the shared validation path" in refused.fix_hint
    assert _verdict(_config("reconstruction", [metric])).passed


def test_a_field_the_shared_path_cannot_supply_is_refused_there_and_named() -> None:
    """Planted: ``qvcr`` needs ``acq_params``, which no shared-path batch carries (noise_cov is supplied, 4dd2ea6e7d)."""
    from spectramr.core.metrics.registry import MetricsRegistry

    assert set(MetricsRegistry.needs("qvcr")) == {"acq_params", "noise_cov"}
    result = _verdict(_config("reconstruction", ["qvcr"]))
    assert not result.passed
    assert "qvcr (needs acq_params, noise_cov; missing acq_params)" in result.message
    assert "no strategy on the shared validation path supplies" in result.fix_hint
    assert "e.g. reconstruction" not in result.fix_hint


def test_the_message_names_strategy_metric_field_and_both_fixes() -> None:
    result = _verdict(_config("gan", ["sense_psnr"]))
    assert "GANTrainingStrategy" in result.message
    assert "missing coil_maps" in result.message
    assert "remove sense_psnr from the arm" in result.fix_hint.lower()
    assert "use a strategy that routes it" in result.fix_hint


def _patch_strategy(monkeypatch: pytest.MonkeyPatch, cls: type) -> None:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    monkeypatch.setattr(TrainingStrategyFactory, "get_strategy_class", lambda self, _c: cls)


def test_a_subclass_inherits_non_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Planted: a strategy subclass of gan routes nothing, like its parent."""

    class _GanChild(GANTrainingStrategy):
        pass

    _patch_strategy(monkeypatch, _GanChild)
    result = _verdict(_config("gan", ["sense_psnr"]))
    assert not result.passed and "_GanChild" in result.message


def test_a_subclass_of_the_shared_path_inherits_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ReconChild(ReconstructionTrainingStrategy):
        pass

    _patch_strategy(monkeypatch, _ReconChild)
    assert _verdict(_config("reconstruction", ["sense_psnr"])).passed


def test_an_unresolvable_metric_set_is_left_to_the_name_checks() -> None:
    """A name nothing owns raises in the resolver; this check must not crash the audit on it."""
    result = _verdict(_config("reconstruction", ["no_such_metric_xyz"]))
    assert result.passed and result.severity == "info"


@pytest.mark.parametrize("where", ["scoring", "metrics"])
def test_a_typo_beside_a_context_metric_does_not_hide_it(where: str) -> None:
    """Planted: the resolver raises on the typo; the context metric must still be refused."""
    names = ["sense_psnr", "no_such_metric_xyz"]
    config = _config("gan", names) if where == "scoring" else _config("gan", None)  # type: ignore[arg-type]
    if where == "metrics":
        config.metrics = SimpleNamespace(compute=names)
    result = _verdict(config)
    assert not result.passed and "sense_psnr" in result.message
    assert "no_such_metric_xyz" not in result.message


def _transform_config(strategy: str, transform: object) -> SimpleNamespace:
    config = _config(strategy, ["psnr"])
    config.validation.scoring.output_transform = transform
    return config


@pytest.mark.parametrize("strategy", ["virtual_fiducial", "ib_vf", "test_time_optimization"])
def test_a_declared_transform_is_refused_where_validation_never_dispatches_it(strategy) -> None:
    """Planted: VF and TTO score their own validation, so the transform is inert (rule 8)."""
    result = _verdict(_transform_config(strategy, "ifft_magnitude"))
    assert not result.passed and "never applied" in result.message
    assert "validation.scoring.output_transform" in result.yaml_keys


@pytest.mark.parametrize("transform", [None, "none"])
def test_no_declared_transform_passes_on_a_strategy_that_never_dispatches(transform) -> None:
    assert _verdict(_transform_config("virtual_fiducial", transform)).passed


def test_a_dispatching_strategy_keeps_its_declared_transform() -> None:
    assert _verdict(_transform_config("reconstruction", "ifft_magnitude")).passed
