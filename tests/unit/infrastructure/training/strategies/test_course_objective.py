import types
from typing import Any, cast

import pytest
import torch

from spectramr.config.schemas.training.base import MultiParameterTrainingConfigSchema
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.course_objective import CourseObjective
from spectramr.infrastructure.training.strategies.multi_param_mapping_strategy import (
    OneShotMultiParameterStrategy,
)
from tests.utils.weight_table_stub import weight_table


def _batch(later_t1=800.0):
    def maps(t1):
        row = torch.tensor([t1, 80.0, 0.7, 8e-4])
        return row.reshape(1, 4, 1, 1).expand(1, 4, 4, 4).clone()

    one = torch.ones(1, 1, 4, 4)
    time = {"TR_ms": torch.tensor([500.0]), "TE_ms": torch.tensor([15.0])}
    return {
        "maps_before": maps(800.0),
        "maps_now": maps(800.0),
        "maps_later": maps(later_t1),
        "lesion_before": one * 0,
        "lesion_now": one * 0,
        "lesion_later": one * 0,
        "course_mask": one,
        "days": torch.tensor([[30.0]]),
        "days_before": torch.tensor([[30.0]]),
        "treatment": torch.tensor([[0]]),
        "acquisition_params": [{**time, "b_s_per_mm2": torch.tensor([0.0])}],
    }


class _NoChange(torch.nn.Module):
    reads_course = True

    def forward(self, x, days, treatment):
        return x


def _strategy():
    s = object.__new__(OneShotMultiParameterStrategy)
    s.device = torch.device("cpu")
    s.loop_state, s._loss_weight_table = LoopState(), weight_table({})
    s.env = cast(Any, types.SimpleNamespace(generator=_NoChange()))
    cfg = MultiParameterTrainingConfigSchema(
        uncertainty_weighting=False, bloch_consistency_lambda=0.0
    )
    s._course = CourseObjective(s, cfg)
    return s


def test_no_change_network_scores_as_the_no_change_baseline():
    s = _strategy()
    out = s.validation_step(None, None, batch_data=_batch(later_t1=1600.0))
    assert out["val_model_map_error"] == out["val_nochange_map_error"]
    assert out["val_nochange_map_error"].item() == pytest.approx(torch.log(torch.tensor(2.0)) / 4)
    assert out["val_nochange_scan_nmse"] > 0
    losses = s._compute_losses_impl(None, None, 0, batch=_batch())
    assert losses["loss_maps"] == 0


def test_a_batch_without_the_course_raises():
    with pytest.raises(ValueError, match="course"):
        _strategy()._course._batch({"maps_now": torch.zeros(1)})


class _Gated(_NoChange):
    def forward(self, x, days, treatment):
        return torch.cat([x, torch.zeros_like(x[:, :1])], dim=1)


def test_a_gated_network_adds_a_gate_term_and_untreated_cases_are_scored_apart():
    s = _strategy()
    s.env.generator = _Gated()
    losses = s._compute_losses_impl(None, None, 0, batch=_batch(later_t1=1600.0))
    assert losses["loss_gate"] > 0
    assert losses["g_total_loss"] == pytest.approx(
        float(losses["loss_maps"] + losses["loss_lesion"] + losses["loss_gate"])
    )
    s._course.reset()
    s.validation_step(None, None, batch_data=_batch(later_t1=1600.0))
    counts = s._course._counts["model_untreated"]
    assert counts[3] / counts[4] == pytest.approx(float(torch.log(torch.tensor(2.0))) / 4)
    treated = _batch(later_t1=1600.0)
    treated["treatment"] = torch.tensor([[1]])
    s._course.reset()
    s.validation_step(None, None, batch_data=treated)
    assert s._course._counts["model_untreated"][4] == 0


def test_a_knob_the_forecast_does_not_read_raises():
    off: dict[str, Any] = {"uncertainty_weighting": False, "bloch_consistency_lambda": 0.0}
    for extra in ({"contrast_weight": 1.0}, {"parameters": ["t1"]}):
        with pytest.raises(ValueError, match="multi_parameter"):
            CourseObjective(
                None, MultiParameterTrainingConfigSchema(**off, **cast(dict[str, Any], extra))
            )


def test_the_objective_is_no_strategy_and_scores_through_one():
    """A ``validation_step`` of its own would be a second, non-canonical step signature."""
    assert not hasattr(CourseObjective, "validation_step")
    assert hasattr(CourseObjective, "score")
