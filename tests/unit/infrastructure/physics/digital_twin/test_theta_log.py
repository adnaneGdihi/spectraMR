"""SPEC-LIFECYCLE-001 D10: the realised-theta log and the G1 regime-mass floor."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.theta_prior import ThetaPriorConfig
from spectramr.infrastructure.physics.digital_twin.theta_log import (
    RealisedThetaLog,
    ThetaCoverageError,
)
from spectramr.infrastructure.physics.digital_twin.theta_prior import ThetaPriorSampler

_PRIOR = ThetaPriorConfig.model_validate(
    {
        "axes": {
            "motion": {
                "family": "uniform",
                "low": 1.0,
                "high": 3.0,
                "regimes": {"mild": (1.0, 2.0), "strong": (2.0, 3.0)},
            }
        },
        "min_regime_mass": 0.1,
    }
)


def _log(floor: float | None = 0.1) -> RealisedThetaLog:
    return RealisedThetaLog(ThetaPriorSampler(_PRIOR), floor=floor)


def test_the_log_keeps_its_sampler_bins_and_floor() -> None:
    log = _log()
    assert (log.bins, log.floor) == (20, 0.1)
    assert log.sampler.prior is _PRIOR


def test_the_floor_is_a_required_keyword() -> None:
    with pytest.raises(TypeError, match="floor"):
        RealisedThetaLog(ThetaPriorSampler(_PRIOR))  # type: ignore[call-arg]


def test_the_coverage_error_names_the_regime_and_carries_its_fields() -> None:
    err = ThetaCoverageError("motion", "strong", 0.02, 0.1, 4)
    assert (err.axis, err.regime, err.mass, err.floor, err.epoch) == (
        "motion",
        "strong",
        0.02,
        0.1,
        4,
    )
    assert "motion/strong" in str(err) and "epoch 4" in str(err)


def test_a_complete_epoch_with_a_regime_under_the_floor_raises() -> None:
    log = _log(0.1)
    log.observe(torch.full((200, 1), 1.5))
    with pytest.raises(ThetaCoverageError) as caught:
        log.close_epoch(3, complete=True)
    assert (caught.value.axis, caught.value.regime, caught.value.epoch) == ("motion", "strong", 3)


def test_the_first_epoch_after_a_resume_is_stamped_partial_and_not_judged() -> None:
    log = _log(0.1)
    log.observe(torch.full((200, 1), 1.5))
    assert log.close_epoch(3, complete=False)["partial"] is True


def test_a_balanced_complete_epoch_closes_without_error_and_resets_the_counters() -> None:
    log = _log(0.1)
    log.observe(torch.linspace(1.0, 2.99, 400).unsqueeze(1))
    assert log.close_epoch(0, complete=True)["partial"] is False
    assert log.close_epoch(1, complete=False)["n_rows"] == 0


def test_observing_a_cuda_tensor_raises() -> None:
    with pytest.raises(ValueError, match=r"cuda|CPU"):
        _log().observe(SimpleNamespace(is_cuda=True))  # type: ignore[arg-type]


def test_observe_counts_with_bucketize_and_bincount_and_never_syncs_the_host() -> None:
    src = ast.parse(inspect.getsource(RealisedThetaLog.observe).replace("    ", "", 1))
    called = {
        n.func.attr
        for n in ast.walk(src)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    assert {"bucketize", "bincount"} <= called
    assert not called & {"item", "cpu", "numpy", "tolist"}


def test_histogram_counts_sum_to_the_rows_and_regime_masses_to_their_share() -> None:
    log = _log(None)
    log.observe(torch.tensor([[1.0], [1.5], [2.0], [2.5], [3.0], [3.0]]))
    out = log.close_epoch(0, complete=True)
    axis = out["axes"]["motion"]
    assert sum(axis["counts"]) == out["n_rows"] == 6
    assert (axis["counts"][0], axis["counts"][-1]) == (0, 0)  # the top of the support is inside
    assert len(axis["edges"]) == log.bins + 1
    assert axis["regimes"]["mild"] == {"count": 2, "mass": pytest.approx(2 / 6)}
    assert axis["regimes"]["strong"] == {"count": 4, "mass": pytest.approx(4 / 6)}


def test_a_row_of_the_wrong_width_raises() -> None:
    with pytest.raises(ValueError, match="theta rows"):
        _log().observe(torch.ones(4, 2))


def test_an_empty_complete_epoch_is_not_judged() -> None:
    assert _log(0.1).close_epoch(0, complete=True)["axes"]["motion"]["regimes"]["mild"] == {
        "count": 0,
        "mass": None,
    }
