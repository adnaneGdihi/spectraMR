"""Tests for the operator-ID training strategy loss computation (Proposal 1).

Exercises ``_compute_losses_impl`` in isolation with a minimal duck-typed
environment (avoiding the full DI bootstrap), confirming that the operator
action, structured-Gaussian NLL, and pushforward-MMD combine into a finite,
differentiable ``g_total_loss``.
"""

# ruff: noqa: E402  (pytest.importorskip must precede torch-dependent imports)

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from spectramr.config.schemas.training.operator_id import OperatorIDConfig
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.operator_id_bch_strategy import (
    OperatorIdBCHTrainingStrategy,
)
from spectramr.models.operator_id.bch_conditioner import BCHOperatorConditioner
from tests.utils.weight_table_stub import weight_table


def _make_strategy(h=16, w=16, modes=None):
    """Build a strategy without the heavy BaseTrainingStrategy.__init__."""
    modes = modes or [
        "motion_rigid",
        "bias_field_multiplicative",
        "b0_phase",
        "gibbs_truncation",
        "rician_noise",
    ]
    op_cfg = OperatorIDConfig(
        mode_dictionary=tuple(modes),
        bch_order=2,
        krylov_dim=16,
        covariance_rank=4,
        mmd_weight=1.0,
        num_contrasts=3,
        rho_bins=8,
    )
    conditioner = BCHOperatorConditioner(
        num_modes=4,
        num_contrasts=3,
        covariance_rank=4,
        rho_bins=8,
        channels=1,
        height=h,
        width=w,
    )
    strat = object.__new__(OperatorIdBCHTrainingStrategy)
    strat.env = SimpleNamespace(generator=conditioner, device=torch.device("cpu"))
    strat.config = SimpleNamespace(training=SimpleNamespace(operator_id=op_cfg))
    strat.device = torch.device("cpu")
    strat._op_cfg = op_cfg
    from spectramr.models.losses.complex.structured_gaussian_nll import StructuredGaussianNLL
    from spectramr.models.losses.image.pushforward_mmd import PushforwardMMD

    strat.nll_loss = StructuredGaussianNLL()
    strat.mmd_loss = PushforwardMMD()
    strat._generators = None
    strat._det_modes = None
    strat._noise_modes = None
    strat._gen_shape = None
    strat.loop_state = LoopState()
    strat._loss_weight_table = weight_table({"structured_gaussian_nll": 1.0})
    return strat


def _tb(x, y, **extra):
    """The production batch shape: a TrainingBatch whose extras live in metadata."""
    from spectramr.data.batch_types import BatchAdapter

    b = x.shape[0]
    fields = {
        "contrast_idx": torch.zeros(b, dtype=torch.long),
        "field_coord": torch.full((b,), -0.522),
        "unpaired": y.clone(),
    }
    fields.update(extra)
    return BatchAdapter.from_dict({"input": y, "target": x, **fields})


def test_compute_losses_returns_finite_total():
    torch.manual_seed(0)
    strat = _make_strategy()
    b, c, h, w = 2, 1, 16, 16
    x = torch.randn(b, c, h, w, dtype=torch.complex64)
    y = torch.randn(b, c, h, w, dtype=torch.complex64)
    out = strat._compute_losses_impl(x, y, epoch=0, batch=_tb(x, y))
    assert "g_total_loss" in out
    assert torch.isfinite(out["g_total_loss"])
    assert torch.isfinite(out["nll_loss"])
    assert torch.isfinite(out["mmd_loss"])


def test_total_loss_is_differentiable_wrt_conditioner():
    torch.manual_seed(1)
    strat = _make_strategy()
    b, c, h, w = 2, 1, 16, 16
    x = torch.randn(b, c, h, w, dtype=torch.complex64)
    y = torch.randn(b, c, h, w, dtype=torch.complex64)
    out = strat._compute_losses_impl(x, y, epoch=0, batch=_tb(x, y))
    out["g_total_loss"].backward()
    grads = [p.grad for p in strat.env.generator.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum() > 0 for g in grads)


def test_accepts_real_interleaved_input():
    """The strategy coerces [B, 2C, H, W] real-interleaved tensors to complex."""
    torch.manual_seed(2)
    strat = _make_strategy()
    b, h, w = 2, 16, 16
    x = torch.randn(b, 2, h, w)  # real-interleaved single complex channel
    y = torch.randn(b, 2, h, w)
    out = strat._compute_losses_impl(x, y, epoch=0, batch=_tb(x, y))
    assert torch.isfinite(out["g_total_loss"])


def test_conditioning_kwargs_are_used():
    torch.manual_seed(3)
    strat = _make_strategy()
    b, c, h, w = 3, 1, 16, 16
    x = torch.randn(b, c, h, w, dtype=torch.complex64)
    y = torch.randn(b, c, h, w, dtype=torch.complex64)
    contrast = torch.tensor([0, 1, 2])
    field = torch.full((b,), -0.522)
    out = strat._compute_losses_impl(
        x, y, epoch=0, batch=_tb(x, y, contrast_idx=contrast, field_coord=field)
    )
    assert torch.isfinite(out["g_total_loss"])


def test_declared_conditioning_without_the_fields_raises():
    strat = _make_strategy()
    x = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    y = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    from spectramr.data.batch_types import BatchAdapter

    tb = BatchAdapter.from_dict({"input": y, "target": x, "unpaired": y})
    with pytest.raises(ValueError, match="contrast_idx and field_coord"):
        strat._compute_losses_impl(x, y, epoch=0, batch=tb)


def test_field_strength_t_is_the_field_coordinate():
    strat = _make_strategy()
    tb = _tb(torch.randn(2, 1, 4, 4), torch.randn(2, 1, 4, 4), field_coord=None)
    tb.metadata["field_strength_t"] = torch.tensor([0.3, 3.0])
    _, beta = strat._conditioning(2, torch.device("cpu"), tb)
    assert torch.allclose(beta, torch.log10(torch.tensor([0.3, 3.0])))


def test_unpaired_term_without_a_pool_raises_and_is_skipped_at_zero_weight():
    from spectramr.data.batch_types import BatchAdapter

    strat = _make_strategy()
    x = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    y = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    extra = {"contrast_idx": torch.zeros(2, dtype=torch.long), "field_coord": torch.zeros(2)}
    tb = BatchAdapter.from_dict({"input": y, "target": x, **extra})
    with pytest.raises(ValueError, match="no 'unpaired' pool"):
        strat._compute_losses_impl(x, y, epoch=0, batch=tb)
    strat._op_cfg = strat._op_cfg.model_copy(update={"mmd_weight": 0.0})
    out = strat._compute_losses_impl(x, y, epoch=0, batch=tb)
    assert float(out["mmd_loss"]) == 0.0


def test_unconditioned_arm_uses_the_declared_constant_coordinate():
    strat = _make_strategy()
    strat._op_cfg = strat._op_cfg.model_copy(update={"contrast_field_conditioning": False})
    c, beta = strat._conditioning(2, torch.device("cpu"), None)
    assert c.tolist() == [0, 0]
    assert torch.allclose(beta, torch.full((2,), float(torch.log10(torch.tensor(0.3)))))


def test_soft_truncation_tau_is_retired_with_its_reason() -> None:
    """No Gibbs soft-projection reads it; declaring it is refused, not ignored."""
    import pytest
    from pydantic import ValidationError

    from spectramr.config.schemas.training.operator_id import OperatorIDConfig

    assert "soft_truncation_tau" not in OperatorIDConfig.model_fields
    with pytest.raises(ValidationError, match=r"soft_truncation_tau` was removed"):
        OperatorIDConfig(soft_truncation_tau=50.0)
