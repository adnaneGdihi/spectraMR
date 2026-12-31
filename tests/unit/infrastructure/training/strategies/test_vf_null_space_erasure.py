"""Null-space marker erasure on the virtual-fiducial validation pass (arm m2)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from spectramr.config.schemas.training.null_space_erasure import NullSpaceErasureConfig
from spectramr.infrastructure.physics.null_space_erasure import NullSpaceMarkerEraser
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies import simulator_builder
from spectramr.infrastructure.training.strategies import virtual_fiducial_strategy as vfs
from spectramr.infrastructure.training.strategies.vf_null_space import NullSpaceErasureHook
from tests.utils.weight_table_stub import weight_table

_H = 16


def _marker() -> torch.Tensor:
    m = torch.zeros(1, 1, _H, _H, dtype=torch.complex64)
    m[0, 0, 4:7, 4:7] = 1.0 + 0.5j
    return m


def test_complex_projection_is_idempotent_and_removes_the_marker() -> None:
    eraser = NullSpaceMarkerEraser(_marker(), epsilon=1e-9)
    y = torch.randn(3, 1, _H, _H, dtype=torch.complex64) + 2.0 * _marker()
    once = eraser(y)
    assert torch.allclose(eraser(once), once, atol=1e-4)
    inner = (_marker().reshape(1, -1).conj() * once.reshape(3, -1)).sum(dim=1)
    assert inner.abs().max() < 1e-3


def test_schema_rejects_unknown_key() -> None:
    with pytest.raises(ValidationError):
        NullSpaceErasureConfig(enabled=True, epsilon=1e-6, apply_at_inferenc=True)


def test_hook_scores_report_zero_residual_and_full_preservation() -> None:
    hook = NullSpaceErasureHook(epsilon=1e-9)
    target = torch.randn(2, 1, _H, _H, dtype=torch.complex64)
    erased = hook.erase(target + 3.0 * _marker(), _marker())
    scores = hook.scores(erased, target, _marker())
    assert scores["val_marker_residual_l2"] < 1e-3
    assert scores["val_null_space_preservation_l2"] < 1e-3


def _bare_strategy(hook: NullSpaceErasureHook | None):
    s = vfs.ConcreteVirtualFiducialStrategy.__new__(vfs.ConcreteVirtualFiducialStrategy)
    marker = _marker()

    class _Twin:
        marker_mask = (marker.abs() > 0).float()

        def __call__(self, target, external_b0_field=None):
            return target + 3.0 * marker, marker, target

    s.simulator = _Twin()
    s.device = torch.device("cpu")
    s.config = SimpleNamespace(model=SimpleNamespace(conditioning=SimpleNamespace(sources=[])))
    s._null_space_hook = hook
    s._build_conditioning_context = lambda *a, **k: None
    s._forward_model = lambda corrupted_norm, marker_residual, **k: corrupted_norm
    return s


def test_validation_pass_erases_the_marker_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr(vfs.ConcreteVirtualFiducialStrategy, "validation_metrics_computer", None)
    monkeypatch.setattr(
        "spectramr.infrastructure.training.utils.domain_inference.infer_output_domain",
        lambda cfg: "image",
    )
    target = torch.rand(2, 1, _H, _H, dtype=torch.complex64) + 1.0
    on = _bare_strategy(NullSpaceErasureHook(1e-9))._score_at_current_twin(
        target, None, cache_visuals=False
    )
    off = _bare_strategy(None)._score_at_current_twin(target, None, cache_visuals=False)

    assert "val_marker_residual_l2" in on and "val_marker_residual_l2" not in off
    assert on["val_marker_residual_l2"] < 1e-2
    assert on["val_psnr"] > off["val_psnr"]
    assert on["val_psnr_unerased"] == pytest.approx(off["val_psnr"], abs=1e-3)


def test_validation_runs_one_pass_for_losses_and_scores(monkeypatch) -> None:
    """The losses and ``val_psnr`` read one corruption: one twin draw, one forward."""
    cls = vfs.ConcreteVirtualFiducialStrategy
    monkeypatch.setattr(cls, "validation_metrics_computer", None)
    monkeypatch.setattr(cls, "generator_model", SimpleNamespace(training=False))
    monkeypatch.setattr(simulator_builder, "loss_inverts_kspace_target", lambda _c: False)
    monkeypatch.setattr(vfs, "ood_accelerations", lambda _c: [])
    monkeypatch.setattr(vfs, "ood_acceleration_readout", lambda *_a: {})
    monkeypatch.setattr(
        "spectramr.infrastructure.training.utils.domain_inference.infer_output_domain",
        lambda cfg: "image",
    )
    s = _bare_strategy(None)
    draws, forwards, scored = [], [], []
    twin = s.simulator

    def counting_twin(target, external_b0_field=None):
        draws.append(1)
        return twin(target, external_b0_field)

    vars(counting_twin)["marker_mask"] = twin.marker_mask
    s.simulator = counting_twin
    s._forward_model = lambda corrupted_norm, *a, **k: forwards.append(1) or corrupted_norm * 0.5
    s._spin_history = s._phase_stego_hook = None
    s.snapshot_source = s._capture_model_output = lambda *a, **k: contextlib.nullcontext()
    s._snapshot_twin_outputs = lambda **k: None
    s._weighted_loss_specs = lambda: []
    s._apply_domain_losses = lambda specs, pred, clean, *a, **k: (
        scored.append((pred, clean)) or (torch.zeros(()), {})
    )
    s.loss_marker = lambda *a, **k: torch.zeros(())
    s._lambda_marker = 0.0
    s._live_or_static_weight = lambda name, static: static
    s._score_field = lambda **k: {}
    s.loop_state = LoopState()
    s._loss_weight_table = weight_table({})
    target = torch.rand(1, 1, _H, _H, dtype=torch.complex64) + 1.0

    out = s._validation_step_body(target, target)

    assert (len(draws), len(forwards)) == (1, 1)
    ((pred, clean),) = scored
    mse = torch.nn.functional.mse_loss(pred.abs(), clean.abs())
    assert out["val_psnr"] == pytest.approx(float(-10 * torch.log10(mse)), abs=1e-4)


def test_a_loss_that_draws_the_twin_again_runs_after_the_scores(monkeypatch) -> None:
    """IB-VF's loss draws the twin itself; the scores read the scored pass's fields."""
    cls = vfs.ConcreteVirtualFiducialStrategy
    monkeypatch.setattr(cls, "generator_model", SimpleNamespace(training=False))
    monkeypatch.setattr(vfs, "ood_accelerations", lambda _c: [])
    monkeypatch.setattr(vfs, "ood_acceleration_readout", lambda *_a: {})
    monkeypatch.setattr(simulator_builder, "loss_inverts_kspace_target", lambda _c: False)
    s = _bare_strategy(None)
    events: list[str] = []
    s.snapshot_source = s._capture_model_output = lambda *a, **k: contextlib.nullcontext()
    s._reconstruct = lambda *a: None
    s._score = lambda *a, **k: events.append("score") or {}
    s._score_field = lambda **k: events.append("field") or {}
    s._compute_losses_impl = lambda *a, **k: events.append("loss") or {}
    target = torch.rand(1, 1, _H, _H, dtype=torch.complex64)

    s._validation_step_body(target, target)

    assert events == ["score", "field", "loss"]
