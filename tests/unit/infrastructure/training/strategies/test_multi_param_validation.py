"""Validation grades the network and the classical fit on the same maps, and feeds the controller."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from spectramr.core.metrics.outcome import NotApplicableSample
from spectramr.infrastructure.physics.signal_models.spin_echo_maps import spin_echo_signal
from spectramr.infrastructure.training.condition_probe import ConditionProbe
from spectramr.infrastructure.training.strategies import multi_param_baseline
from spectramr.infrastructure.training.strategies.multi_param_mapping_strategy import (
    OneShotMultiParameterStrategy,
)
from spectramr.infrastructure.training.strategies.multi_param_validation import contrast_nmse

PROTOCOLS = [(500.0, 15.0, 0.0), (4000.0, 15.0, 0.0), (4000.0, 90.0, 0.0), (4000.0, 90.0, 1000.0)]


class _Truth(torch.nn.Module):
    """Returns the true maps with T1 scaled by ``gain``."""

    def __init__(self, maps, lesion, gain):
        super().__init__()
        self.out = {**maps, "t1_ms": maps["t1_ms"] * gain, "segmentation": 20 * lesion - 10}

    def forward(self, x):
        return self.out


def _case(gain):
    one = torch.ones(2, 1, 4, 4)
    maps = {"t1_ms": 830 * one, "t2_ms": 70 * one, "pd": 0.7 * one, "adc": 0.8e-3 * one}
    lesion = torch.zeros(2, 1, 4, 4)
    lesion[0, 0, :2] = 1
    observed = spin_echo_signal(maps["t1_ms"], maps["t2_ms"], maps["pd"], maps["adc"], PROTOCOLS)
    table = [
        {k: torch.full((2,), v) for k, v in zip(("TR_ms", "TE_ms", "b_s_per_mm2"), p, strict=True)}
        for p in PROTOCOLS
    ]
    batch = {
        **maps, "observed_contrasts": observed, "acquisition_params": table, "lesion_mask": lesion,
        "map_mask": one, "condition_index": torch.tensor([0, 1]), "subject_id": ["a", "b"],
    }  # fmt: skip
    s = object.__new__(OneShotMultiParameterStrategy)
    s.device, s._log_sigmas = torch.device("cpu"), None
    s._mp_cfg = SimpleNamespace(
        parameters=["t1", "t2", "pd", "adc", "segmentation"], bloch_consistency_lambda=0.0
    )
    s.env = cast(Any, SimpleNamespace(generator=_Truth(maps, lesion, gain)))
    cells = [SimpleNamespace(preset=name) for name in "xy"]
    s._condition_probe = ConditionProbe(cast(Any, SimpleNamespace(cells=cells, reported=cells)))
    return s, batch


def test_errors_cells_and_lesion_rows():
    s, batch = _case(gain=2.0)
    out = s.validation_step(None, None, batch_data=batch, batch_idx=0)
    assert out["val_t1_error"].item() == pytest.approx(0.6931, abs=1e-3)
    assert out["val_t2_error"].item() == 0
    assert out["val_fit_t1_error"].item() < 0.04
    sums = s._condition_probe.sums
    assert (sums[:2, 0] > sums[:2, 1]).all() and sums[:, 2].tolist() == [1, 1, 0]
    rows = s._condition_probe.lesions.rows()
    assert [(r["subject_id"], r["protocol"]) for r in rows] == [
        ("a", n) for n in ("t1", "t2", "pd", "adc")
    ]
    assert rows[0]["mean"] == pytest.approx(1660) and rows[0]["mean_target"] == pytest.approx(830)
    assert s.finalize_validation()["val_lesion_dice"] == 1.0


def test_samples_of_different_protocols_are_fitted_one_by_one(monkeypatch):
    s, batch = _case(gain=1.0)
    te = batch["acquisition_params"][0]["TE_ms"].clone()
    te[1:] = te[1:] + 5.0
    batch["acquisition_params"][0]["TE_ms"] = te
    seen, fit = [], multi_param_baseline.classical_fit
    monkeypatch.setattr(
        multi_param_baseline,
        "classical_fit",
        lambda images, protocols, table, present: (
            seen.append(protocols),
            fit(images, protocols, table, present),
        )[1],
    )
    out = s.validation_step(None, None, batch_data=batch, batch_idx=0)
    assert [p[0][1] for p in seen] == te.tolist() and out["val_fit_t1_error"].isfinite()


def test_a_network_is_handed_the_protocols_and_a_change_of_them_is_refused():
    s, batch = _case(gain=1.0)
    s.env.generator.reads_protocols = True
    assert s._contrast_inputs(batch) == {"protocols": PROTOCOLS}
    s._session_protocols = [(1.0, 1.0, 0.0)]
    with pytest.raises(ValueError, match="was handed the protocols"):
        s.env.generator.forward = lambda x, protocols: s.env.generator.out
        s.validation_step(None, None, batch_data=batch, batch_idx=0)


def test_a_course_objective_scores_its_own_batches() -> None:
    from spectramr.infrastructure.training.strategies.multi_param_validation import (
        MultiParameterValidationMixin,
    )

    mixin = MultiParameterValidationMixin()
    mixin._course = type("C", (), {"score": lambda self, batch, i: {"seen": (batch, i)}})()
    assert cast(Any, mixin).validation_step(None, None, batch_data="b", batch_idx=2) == {
        "seen": ("b", 2)
    }


def test_the_held_out_writer_is_handed_every_item(monkeypatch) -> None:
    from spectramr.infrastructure.training.strategies import multi_param_validation

    seen = []
    monkeypatch.setattr(
        multi_param_validation, "export_outputs", lambda w, cfg, pred, batch, i: seen.append((w, i))
    )
    s, batch = _case(gain=1.0)
    s.validation_step(None, None, batch_data=batch, batch_idx=0)
    assert not seen and not s.exports_session_outputs
    s._test_session_writer = "writer"
    s.validation_step(None, None, batch_data=batch, batch_idx=3)
    assert seen == [("writer", 3)]


def test_partial_truth_scores_only_the_maps_a_batch_holds() -> None:
    s, batch = _case(gain=2.0)
    s._mp_cfg.partial_truth = True
    del batch["t1_ms"]
    s._condition_probe = None
    out = s.validation_step(None, None, batch_data=batch, batch_idx=0)
    assert "val_t1_error" not in out and out["val_t2_error"].item() == 0
    batch["has_t2"] = torch.tensor([False, False])
    out = s.validation_step(None, None, batch_data=batch, batch_idx=1)
    assert isinstance(out["val_t2_error"], NotApplicableSample)
    assert isinstance(out["val_fit_t2_error"], NotApplicableSample)
    assert s.finalize_validation()["val_lesion_dice"] == 1.0


def test_without_a_scan_agent_no_policy_metric_is_declared() -> None:
    from spectramr.infrastructure.training.strategies.multi_param_validation import (
        MultiParameterValidationMixin,
    )

    assert MultiParameterValidationMixin._agent is None


def test_contrast_nmse_is_scored_inside_the_object_on_items_with_a_truth():
    reference = torch.ones(2, 3, 4, 4)
    pred = {"synthesis": 1.5 * reference[:, [0, 2]]}
    term = SimpleNamespace(contrasts=[0, 2])
    mask = torch.zeros(2, 1, 4, 4)
    mask[..., :2] = 1
    pred["synthesis"][..., 2:] = 100.0  # outside the object
    batch = {"reference_contrasts": reference}
    assert float(cast(Any, contrast_nmse(term, pred, batch, mask))) == pytest.approx(0.25)
    batch["has_reference_contrasts"] = torch.tensor([False, False])
    assert isinstance(contrast_nmse(term, pred, batch, mask), NotApplicableSample)
    assert isinstance(contrast_nmse(term, pred, {}, mask), NotApplicableSample)
    coils = torch.zeros(2, 2, 4, 4)
    coils[:, 0, :, :2] = 1
    measured = {"reference_contrasts": reference, "sensitivity_complex": coils}
    scored = contrast_nmse(term, pred, measured, torch.ones_like(mask))
    assert float(cast(Any, scored)) == pytest.approx(0.25)


def test_the_step_reports_the_contrast_nmse_of_a_requested_contrast_output():
    s, batch = _case(gain=1.0)
    s._mp_cfg.universal = SimpleNamespace(synthesis=SimpleNamespace(contrasts=None, weight=1.0), policy=None)
    batch["reference_contrasts"] = torch.ones_like(batch["observed_contrasts"])
    s.env.generator.out["synthesis"] = 1.5 * batch["reference_contrasts"]
    s.env.generator.out["synthesis_log_var"] = torch.zeros_like(batch["reference_contrasts"])
    out = s.validation_step(None, None, batch_data=batch, batch_idx=0)
    assert out["val_contrast_nmse"].item() == pytest.approx(0.25)


def test_a_pass_without_a_lesion_reports_no_dice():
    s, _ = _case(gain=1.0)
    s.reset_validation_metrics()
    healthy = torch.zeros((1, 1, 4, 4))
    s._count_lesion(healthy - 1, healthy)
    assert "val_lesion_dice" not in s.finalize_validation()
