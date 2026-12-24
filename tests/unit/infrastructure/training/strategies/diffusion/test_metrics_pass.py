"""The validation metric pass: a delegate on the class, a per-call collaborator, six ordered stages."""

from __future__ import annotations

import inspect

import pytest

from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    measurement_metrics,
    metrics_basis,
    metrics_pass,
    t0_probe,
)

from .._diffusion_source import METRICS_STAGES

_STAGE_CALLS = (
    "scale_and_rung_state(",
    "scoring_basis(",
    "loss_terms(",
    "image_inputs(",
    "metric_passes(",
    "merge_and_report(",
)


def test_the_delegate_builds_the_collaborator_per_call_and_keeps_the_full_signature() -> None:
    method = DiffusionTrainingStrategy._compute_validation_metrics
    assert "DiffusionValidationMetrics(self).run(" in inspect.getsource(method)
    params = inspect.signature(method).parameters
    assert params["emit_reports"].default is True and params["batch_idx"].default == 0
    assert not any("metrics_collab" in name for name in vars(DiffusionTrainingStrategy))


def test_stages_run_in_the_original_order() -> None:
    src = inspect.getsource(metrics_pass._run)
    positions = [src.index(call) for call in _STAGE_CALLS]
    assert positions == sorted(positions)


def test_the_context_holds_only_names_the_stages_exchange() -> None:
    fields = set(metrics_pass.MetricsContext.__slots__)
    assert {"denom_scale", "hr_fakes_for_metrics", "target_for_metrics", "metrics"} <= fields


def test_the_stage_modules_are_the_ones_the_source_helper_names() -> None:
    assert METRICS_STAGES[-1] == "metrics_pass" and len(METRICS_STAGES) == 7


@pytest.mark.parametrize(
    ("module", "name", "wrapper"),
    [
        (measurement_metrics, "routes_context_metric", classmethod),
        (t0_probe, "_t0_probe_dropped_metrics", classmethod),
        (measurement_metrics, "_measurement_aware_metrics", None),
        (measurement_metrics, "_process_degrades_off_grid", None),
        (t0_probe, "_cold_rung_input_and_mask", None),
        (t0_probe, "_t0_pre_dc_probe_metrics", None),
    ],
)
def test_helpers_are_bound_into_the_class_body(module, name, wrapper) -> None:
    bound = vars(DiffusionTrainingStrategy)[name]
    if wrapper is None:
        assert bound is getattr(module, name)
    else:
        assert isinstance(bound, wrapper) and bound.__func__ is getattr(module, name)


def test_a_name_a_stage_binds_on_some_paths_only_is_read_from_the_context_first() -> None:
    """``_maps_kw`` is assigned inside a branch of the basis stage; the closing store needs a bound local."""
    src = inspect.getsource(metrics_basis.scoring_basis)
    assert src.index("_maps_kw = ctx._maps_kw") < src.index("ctx._maps_kw = _maps_kw")
