"""Regression tests for the 2026-06 audit of QSpaceDiffusionStrategy.

Audit section "### qspace_diffusion_strategy" (TODO/_high_triage_full.txt,
TODO/strategy_audit_2026_05_31_unreviewed_findings.txt). Three
strategy-local defects were fixed in
``infrastructure/training/strategies/qspace_diffusion_strategy.py``:

#1 [high] Bare ``except Exception: return base`` swallowed SH/lstsq failures
   and silently degraded the arm to vanilla reconstruction (no q-space
   regulariser). FIX: removed the catch so any error propagates (pitfall
   #3/#9 — no silent fallbacks).
#2 [low] Dead, type-confused line ``b0_anchor = base.new_zeros(()) if
   hasattr(base, "new_zeros") else ...`` was immediately overwritten by the
   next line. FIX: deleted the dead branch.
#3 [medium] The SH basis ``Y`` (and ``orders``) was built on ``bvecs.device``
   while the lstsq co-locates with ``signal``; a device mismatch was hidden
   by the bare except (#1). FIX: ``Y = Y.to(signal.device)`` /
   ``orders = orders.to(signal.device)`` before the lstsq.

The tests build the strategy via ``object.__new__`` (bypassing the heavy
parent ``__init__``) and patch ``ReconstructionTrainingStrategy._compute_losses_impl``
to return a controlled base dict so they isolate the q-space behavior — the
same idiom as ``test_low_rank_sparse_decompose.py``.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from spectramr.infrastructure.training.strategies.qspace_diffusion_strategy import (
    QSpaceDiffusionStrategy,
    build_sh_basis_unit_sphere,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from tests.unit.infrastructure.training.strategies._shared_step_stub import shared_step_stub


def _make_strategy() -> QSpaceDiffusionStrategy:
    """A strategy with only the attrs ``_compute_losses_impl`` touches."""
    s = object.__new__(QSpaceDiffusionStrategy)
    # Class-level knobs are inherited via the class; nothing else is needed
    # because the tested path only reads sh_max_order/lambda_* and the batch.
    s._last_prediction = torch.zeros(1, 1, 4, 4)
    return s


def _base_dict() -> dict[str, torch.Tensor]:
    """Mimic the parent's return: a recon loss bound to its own graph."""
    total = (torch.zeros(1, requires_grad=True) + 1.0).squeeze(0)
    return {"loss_total": total, "g_total_loss": total}


def _unit_bvecs(n_dir: int) -> torch.Tensor:
    """``n_dir`` reproducible non-degenerate gradient directions on S^2."""
    g = torch.Generator().manual_seed(0)
    v = torch.randn(n_dir, 3, generator=g)
    return v / v.norm(dim=-1, keepdim=True)


class TestNoSilentFallback:
    """#1 — an lstsq/SH failure must propagate, not return the base recon."""

    def test_shape_mismatch_raises_instead_of_returning_base(self):
        s = _make_strategy()
        # signal direction-count (5) deliberately != bvecs count (10) so the
        # lstsq inside fit_sh_coefs raises a RuntimeError. Pre-fix this was
        # swallowed and ``base`` returned silently.
        signal = torch.randn(1, 5, 4, 4)
        bvecs = _unit_bvecs(10)
        batch = {"dwi_signal": signal, "b_vectors": bvecs}

        with patch.object(
            ReconstructionTrainingStrategy,
            "_compute_losses_impl",
            shared_step_stub(lambda self, **kw: _base_dict()),
        ):
            with pytest.raises(RuntimeError):
                s._compute_losses_impl(input_batch=batch, epoch=0)


class TestRegulariserRuns:
    """Happy path: with matching shapes on a single device the q-space
    regulariser terms are added (the swallow no longer hides anything, and
    the device co-location keeps lstsq valid)."""

    def test_sh_terms_present_and_added_to_total(self):
        s = _make_strategy()
        n_dir = 15  # enough directions for max_order=4 (K=15 SH coefs)
        signal = torch.randn(1, n_dir, 4, 4, requires_grad=True)
        bvecs = _unit_bvecs(n_dir)
        batch = {"dwi_signal": signal, "b_vectors": bvecs}

        base_before = _base_dict()
        total_before = base_before["loss_total"].detach().clone()
        with patch.object(
            ReconstructionTrainingStrategy,
            "_compute_losses_impl",
            shared_step_stub(lambda self, **kw: base_before),
        ):
            out = s._compute_losses_impl(input_batch=batch, epoch=0)

        assert "loss_sh_laplace_beltrami" in out
        # The Laplace-Beltrami term is the reliable witness the SH fit ran.
        assert out["loss_sh_laplace_beltrami"].item() >= 0.0
        # The total absorbed the extra regulariser term.
        assert out["loss_total"].item() != total_before.item()

    def test_the_penalties_reach_the_generator_through_the_prediction(self):
        s = _make_strategy()
        n_dir = 15
        s._last_prediction = torch.randn(1, n_dir, 4, 4, requires_grad=True)
        batch = {"dwi_signal": torch.randn(1, n_dir, 4, 4), "b_vectors": _unit_bvecs(n_dir)}
        with patch.object(
            ReconstructionTrainingStrategy,
            "_compute_losses_impl",
            shared_step_stub(lambda self, **kw: _base_dict()),
        ):
            out = s._compute_losses_impl(input_batch=batch, epoch=0)
        out["loss_total"].backward()
        assert s._last_prediction.grad is not None
        assert s._last_prediction.grad.abs().sum() > 0

    def test_b0_anchor_added_when_m0_map_present(self):
        s = _make_strategy()
        n_dir = 15
        signal = torch.randn(1, n_dir, 4, 4)
        bvecs = _unit_bvecs(n_dir)
        batch = {
            "dwi_signal": signal,
            "b_vectors": bvecs,
            "M0_map": torch.randn(1, 1, 4, 4),
        }
        with patch.object(
            ReconstructionTrainingStrategy,
            "_compute_losses_impl",
            shared_step_stub(lambda self, **kw: _base_dict()),
        ):
            out = s._compute_losses_impl(input_batch=batch, epoch=0)
        assert "loss_b0_anchor" in out

    def test_b0_anchor_is_zero_for_an_isotropic_signal_equal_to_m0(self):
        # An isotropic S = M0 has c_00 = M0 / Y_00, so comparing c_00 itself scored 2.54 * M0.
        s = _make_strategy()
        n_dir = 15
        batch = {
            "dwi_signal": torch.full((1, n_dir, 4, 4), 2.0),
            "b_vectors": _unit_bvecs(n_dir),
            "M0_map": torch.full((1, 1, 4, 4), 2.0),
        }
        with patch.object(
            ReconstructionTrainingStrategy, "_compute_losses_impl", shared_step_stub(lambda self, **kw: _base_dict())
        ):
            out = s._compute_losses_impl(input_batch=batch, epoch=0)
        assert out["loss_b0_anchor"].item() < 1e-4


class TestDeviceColocation:
    """#3 — Y/orders must be moved onto signal.device before the lstsq."""

    def test_build_basis_lives_on_bvecs_device_so_move_is_required(self):
        # Documents WHY the fix is needed: the basis is created on bvecs.device,
        # so when bvecs and signal diverge the move is the only safeguard.
        bvecs = _unit_bvecs(15)
        Y, orders = build_sh_basis_unit_sphere(bvecs, max_order=4)
        assert Y.device == bvecs.device
        assert orders.device == bvecs.device


def test_directions_without_a_signal_to_regularise_raise() -> None:
    s = _make_strategy()
    batch = {"b_vectors": _unit_bvecs(15)}
    stub = shared_step_stub(lambda self, **kw: _base_dict())
    with (
        patch.object(ReconstructionTrainingStrategy, "_compute_losses_impl", stub),
        pytest.raises(ValueError, match="no channel per direction"),
    ):
        s._compute_losses_impl(input_batch=batch, epoch=0)


def test_one_step_fits_the_coefficients_once(monkeypatch) -> None:
    s = _make_strategy()
    fits: list[int] = []
    fit = QSpaceDiffusionStrategy.fit_sh_coefs
    monkeypatch.setattr(s, "fit_sh_coefs", lambda *a: (fits.append(1), fit(s, *a))[1])
    batch = {"dwi_signal": torch.randn(1, 15, 4, 4), "b_vectors": _unit_bvecs(15)}
    stub = shared_step_stub(lambda self, **kw: _base_dict())
    with patch.object(ReconstructionTrainingStrategy, "_compute_losses_impl", stub):
        out = s._compute_losses_impl(input_batch=batch, epoch=0)
    assert {"loss_sh_laplace_beltrami", "loss_sh_sparse_high"} <= set(out)
    assert fits == [1]
