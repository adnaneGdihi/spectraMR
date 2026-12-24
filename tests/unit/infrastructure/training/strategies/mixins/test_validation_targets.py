"""Scoring against every other repetition: slot 0 as before, slot 1 pooled per input."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch

from spectramr.core.metrics.outcome import NotApplicableSample
from spectramr.infrastructure.training.strategies.mixins import validation_targets as vt

pytestmark = pytest.mark.unit

#: psnr needs a reference, brenner_focus does not.
_NAMES = ("psnr", "brenner_focus")


class _Computer:
    def __init__(self) -> None:
        self.last_not_applicable = {"slot0": "kept"}
        self.suspended = []

    def get_metric_names(self):
        return list(_NAMES)

    @contextlib.contextmanager
    def suspend_summary(self):
        self.suspended.append(True)
        yield


def _strategy(mode: str = "all_other_reps") -> SimpleNamespace:
    config = SimpleNamespace(
        data=SimpleNamespace(
            val_target_mode=mode,
            processing=SimpleNamespace(enable_kspace_normalization=False),
        )
    )
    return SimpleNamespace(
        config=config,
        adapter_chains={},
        validation_metrics_computer=_Computer(),
        _rung_mask="mask",
        _zf_measurement="zf",
        _rung_acquired="acq",
    )


def _score_recorder(strategy):
    """A scoring seam whose reference metric is a row mean, and which pops its stashes."""
    calls = []

    def score(pred, target, *, batch_data, emit_reports=True, **_):
        calls.append({"emit": emit_reports, "mask": strategy._rung_mask, "target": target.clone()})
        strategy._rung_mask = strategy._zf_measurement = strategy._rung_acquired = None
        strategy.validation_metrics_computer.last_not_applicable = {"slot": len(calls)}
        err = (pred - target).abs().flatten(1).mean(1)
        zf_err = target.abs().flatten(1).mean(1)
        return {
            "val_psnr": float(-err.mean()),
            "val_zf_psnr": float(-zf_err.mean()),
            "val_zf_delta_psnr": float(-err.mean() + zf_err.mean()),
            "val_brenner_focus": float(pred.abs().mean()),
            "val_loss": float(err.mean()),
        }

    return score, calls


def _batch(target_alt: torch.Tensor, present: list[bool]) -> dict:
    return {"target_alt": target_alt, "target_alt_present": torch.tensor(present)}


def _tensors(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(2, 2, 4, 4, generator=g) for _ in range(3))


def test_equal_targets_give_identical_pooled_and_per_target_columns() -> None:
    strategy = _strategy()
    score, calls = _score_recorder(strategy)
    pred, target, _ = _tensors()
    out = vt.score_validation_targets(
        strategy, score, pred, target, _batch(target.clone(), [True, True])
    )
    assert out["val_psnr"] == out["val_psnr_tgt1"] == out["val_psnr_tgt2"]
    single, _ = _score_recorder(_strategy())
    alone = single(pred, target, batch_data=None)
    assert {k: out[k] for k in alone} == alone
    assert len(calls) == 2


def test_two_targets_pool_per_input_and_keep_each_slot() -> None:
    strategy = _strategy()
    score, calls = _score_recorder(strategy)
    pred, target, alt = _tensors()
    out = vt.score_validation_targets(strategy, score, pred, target, _batch(alt, [True, True]))
    first = -(pred - target).abs().mean().item()
    second = -(pred - alt).abs().mean().item()
    assert out["val_psnr_tgt1"] == pytest.approx(first)
    assert out["val_psnr_tgt2"] == pytest.approx(second)
    assert out["val_psnr"] == pytest.approx((first + second) / 2)
    assert out["val_zf_delta_psnr"] == pytest.approx(out["val_psnr"] - out["val_zf_psnr"])
    # Slot 1 reports nothing, gets the rung stashes back and cannot count a summary twice.
    assert [c["emit"] for c in calls] == [True, False]
    assert [c["mask"] for c in calls] == ["mask", "mask"]
    assert strategy.validation_metrics_computer.suspended == [True]
    assert strategy.validation_metrics_computer.last_not_applicable == {"slot": 1}
    # No-reference metrics and the loss are slot 0's, with no per-target columns.
    assert "val_brenner_focus_tgt2" not in out and "val_loss_tgt1" not in out


def test_a_row_without_a_second_repetition_pools_its_one_target() -> None:
    """FLAIR (n = 2): target_alt is zero-filled and flagged absent."""
    strategy = _strategy()
    score, calls = _score_recorder(strategy)
    pred, target, alt = _tensors()
    alt[1] = 0.0
    out = vt.score_validation_targets(strategy, score, pred, target, _batch(alt, [True, False]))
    torch.testing.assert_close(calls[1]["target"][1], target[1])
    torch.testing.assert_close(calls[1]["target"][0], alt[0])
    per_row_first = -(pred - target).abs().flatten(1).mean(1)
    per_row_second = -(pred - alt).abs().flatten(1).mean(1)
    pooled = torch.stack([(per_row_first[0] + per_row_second[0]) / 2, per_row_first[1]]).mean()
    assert out["val_psnr"] == pytest.approx(pooled.item())


def test_an_all_flair_batch_pools_to_slot_zero() -> None:
    strategy = _strategy()
    score, _ = _score_recorder(strategy)
    pred, target, _ = _tensors()
    out = vt.score_validation_targets(
        strategy, score, pred, target, _batch(torch.zeros_like(target), [False, False])
    )
    assert out["val_psnr"] == out["val_psnr_tgt1"] == out["val_psnr_tgt2"]


def test_other_modes_score_once_with_no_new_keys() -> None:
    strategy = _strategy(mode="rep_pair")
    score, calls = _score_recorder(strategy)
    pred, target, _ = _tensors()
    out = vt.score_validation_targets(strategy, score, pred, target, None)
    assert len(calls) == 1 and not any(k.endswith(vt.TARGET_SUFFIXES) for k in out)


def test_a_batch_without_target_alt_raises() -> None:
    strategy = _strategy()
    score, _ = _score_recorder(strategy)
    pred, target, _ = _tensors()
    with pytest.raises(ValueError, match="target_alt"):
        vt.score_validation_targets(strategy, score, pred, target, {})


def test_a_pre_loss_target_chain_is_refused() -> None:
    strategy = _strategy()
    strategy.adapter_chains = {"pre_loss_target": ["chain"]}
    score, _ = _score_recorder(strategy)
    pred, target, alt = _tensors()
    with pytest.raises(ValueError, match="pre_loss_target"):
        vt.score_validation_targets(strategy, score, pred, target, _batch(alt, [True, True]))


def test_a_pooled_key_slot_one_lost_raises() -> None:
    with pytest.raises(KeyError, match="val_psnr"):
        vt.pool_target_scores({"val_psnr": 1.0}, {}, ("psnr",))


def _na() -> NotApplicableSample:
    return NotApplicableSample("no_anatomy_under_the_coil_maps")


def test_a_pooled_value_not_applicable_on_both_targets_stays_not_applicable() -> None:
    out = vt.pool_target_scores(
        {"val_bias_squared": _na(), "val_zf_bias_squared": 4.0},
        {"val_bias_squared": _na(), "val_zf_bias_squared": 2.0},
        ("bias_squared",),
    )
    assert isinstance(out["val_bias_squared"], NotApplicableSample)
    assert out["val_bias_squared"].reason == "no_anatomy_under_the_coil_maps"
    assert isinstance(out["val_bias_squared_tgt1"], NotApplicableSample)
    assert isinstance(out["val_bias_squared_tgt2"], NotApplicableSample)
    assert out["val_zf_bias_squared"] == 3.0


def test_a_pooled_value_not_applicable_on_one_target_is_the_others_value() -> None:
    first = {"val_x": _na(), "val_zf_x": _na(), "val_zf_delta_x": _na()}
    second = {"val_x": 6.0, "val_zf_x": 2.0, "val_zf_delta_x": 4.0}
    out = vt.pool_target_scores(first, second, ("x",))
    assert out["val_x"] == 6.0 and type(out["val_x"]) is float
    assert out["val_zf_x"] == 2.0
    assert isinstance(out["val_x_tgt1"], NotApplicableSample) and out["val_x_tgt2"] == 6.0
    swapped = vt.pool_target_scores(second, first, ("x",))
    assert swapped["val_x"] == 6.0 and type(swapped["val_x"]) is float


def test_neither_target_not_applicable_keeps_the_arithmetic() -> None:
    out = vt.pool_target_scores({"val_x": 2.0}, {"val_x": 4.0}, ("x",))
    assert out["val_x"] == 3.0 and type(out["val_x"]) is float


def test_the_delta_of_a_not_applicable_pooled_value_is_not_applicable() -> None:
    first = {"val_x": _na(), "val_zf_x": 2.0, "val_zf_delta_x": _na()}
    out = vt.pool_target_scores(first, dict(first), ("x",))
    assert isinstance(out["val_zf_delta_x"], NotApplicableSample)


def test_a_full_coil_reference_is_refused() -> None:
    """eval_keep_reference: full reads repetition 1's reference off the batch for both slots."""
    from spectramr.data.stage_common.stage_keys import FULL_COIL_REFERENCE_KEY

    strategy = _strategy()
    score, _ = _score_recorder(strategy)
    pred, target, alt = _tensors()
    batch = {**_batch(alt, [True, True]), FULL_COIL_REFERENCE_KEY: target.clone()}
    with pytest.raises(ValueError, match="full-coil reference"):
        vt.score_validation_targets(strategy, score, pred, target, batch)


def _real_seam(target_mode: str = "all_other_reps"):
    """``self`` running the real ``_compute_validation_metrics`` (no model), as the routing test does."""
    from unittest.mock import MagicMock

    from tests.unit.infrastructure.training.strategies.test_diffusion_validation_phase_routing import (
        _phase_only_pair,
    )
    from tests.unit.infrastructure.training.strategies.test_diffusion_validation_phase_routing import (
        _strategy as _routing_strategy,
    )

    pred, target, smaps = _phase_only_pair()
    mock = _routing_strategy(smaps)
    mock.config.data.val_target_mode = target_mode
    mock.adapter_chains = {}
    mock._rung_mask = mock._rung_acquired = None
    assert isinstance(mock, MagicMock)
    return mock, pred, target


def _real_score(mock, pred, target, batch):
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy

    def score(p, t, *, batch_data, **kwargs):
        return DiffusionTrainingStrategy._compute_validation_metrics(
            mock, p, t, t.clone(), torch.zeros(p.shape[0], dtype=torch.long), batch_data,
            torch.ones(p.shape[0]), **kwargs,
        )  # fmt: skip

    return vt.score_validation_targets(mock, score, pred, target, batch)


def test_equal_targets_through_the_real_scoring_seam_give_identical_columns() -> None:
    mock, pred, target = _real_seam()
    out = _real_score(mock, pred, target, _batch(target.clone(), [True, True]))
    for name in ("psnr", "phase_mse"):
        first, second = float(out[f"val_{name}_tgt1"]), float(out[f"val_{name}_tgt2"])
        assert first == second == pytest.approx(float(out[f"val_{name}"]))


def test_a_shifted_second_target_moves_only_its_own_column_on_the_real_seam() -> None:
    mock, pred, target = _real_seam()
    out = _real_score(mock, pred, target, _batch(2.0 * target, [True, True]))
    assert float(out["val_psnr_tgt1"]) != float(out["val_psnr_tgt2"])
    pooled = (float(out["val_psnr_tgt1"]) + float(out["val_psnr_tgt2"])) / 2
    assert float(out["val_psnr"]) == pytest.approx(pooled)
