"""``fmri_kspace_strategies``: the L1 BOLD reconstruction and the EPI distortion strategy."""
from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies import fmri_kspace_strategies as mod
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.fmri_kspace_strategies import (
    SpatiotemporalAdaptiveSFCReconStrategy,
)
from tests.utils.weight_table_stub import weight_table


def _knobs(lambda_mu: float, lambda_t: float) -> types.SimpleNamespace:
    block = types.SimpleNamespace(lambda_mu=lambda_mu, lambda_t=lambda_t)
    return types.SimpleNamespace(spatiotemporal_adaptive_sfc_recon=block)


class _Ident(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_inline_l1_takes_the_declared_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """#2331: the arms declare l1 at 10.0; the strategy computed it at 1.0."""

    def _init(self, env=None, **kwargs):
        self.loop_state = LoopState()
        self.config = types.SimpleNamespace(training=_knobs(0.0, 0.0))

    monkeypatch.setattr(BaseTrainingStrategy, "__init__", _init)
    monkeypatch.setattr(mod, "declared_loss_weights", lambda config: {"l1": 10.0})
    s = SpatiotemporalAdaptiveSFCReconStrategy(env=None)
    s._loss_weight_table = weight_table({"l1": 10.0})
    s.env = types.SimpleNamespace(generator=_Ident())
    x, y = torch.zeros(1, 1, 4, 8, 8), torch.ones(1, 1, 4, 8, 8)
    out = s._compute_losses_impl(x, y, epoch=0)
    assert float(out["g_total_loss"]) == pytest.approx(10.0)
    assert float(out["spatiotemporal_sfc_recon"]) == pytest.approx(1.0)

    monkeypatch.setattr(mod, "declared_loss_weights", lambda config: {})
    with pytest.raises(ValueError, match=r"losses\.image_losses"):
        SpatiotemporalAdaptiveSFCReconStrategy(env=None)


@pytest.mark.parametrize(("lambda_mu", "lambda_t"), [(0.01, 0.0), (0.0, 0.01)])
def test_a_declared_beltrami_weight_is_refused(
    monkeypatch: pytest.MonkeyPatch, lambda_mu: float, lambda_t: float
) -> None:
    """No map is predicted on this route, so there is no Beltrami coefficient to penalise."""

    def _init(self, env=None, **kwargs):
        self.config = types.SimpleNamespace(training=_knobs(lambda_mu, lambda_t))

    monkeypatch.setattr(BaseTrainingStrategy, "__init__", _init)
    monkeypatch.setattr(mod, "declared_loss_weights", lambda config: {"l1": 1.0})
    with pytest.raises(ValueError, match="lambda_mu"):
        SpatiotemporalAdaptiveSFCReconStrategy(env=None)  # ty: ignore[invalid-argument-type]


# --- idea_2: what BeltramiEPIDistortionStrategy validates and owns (#1768) ----


def _epi_strategy(field_hz: float):
    from spectramr.infrastructure.training.strategies.fmri_kspace_strategies import (
        BeltramiEPIDistortionStrategy,
    )

    class _Field(nn.Module):
        def forward(self, x):
            return torch.full_like(x, field_hz)

    s = object.__new__(BeltramiEPIDistortionStrategy)
    s.loop_state = LoopState()
    s.env = types.SimpleNamespace(generator=_Field())
    s.device = torch.device("cpu")
    s.t_esp = 0.5e-3
    s.phase_encode_axis = -2
    s.config = types.SimpleNamespace(
        validation=types.SimpleNamespace(
            scoring=types.SimpleNamespace(compute=["psnr"], primary="psnr", transform=None)
        ),
        metrics=None,
    )
    return s


def test_validation_grades_the_epi_the_field_predicts_not_the_field_itself() -> None:
    """The generator emits Hz; ``val_psnr`` used to compare that field with the
    undistorted image. It now warps the target by the predicted field and grades
    that against the observed EPI, so the correct field scores best."""
    from spectramr.infrastructure.physics.epi_forward import apply_epi_distortion

    torch.manual_seed(0)
    yy = torch.linspace(0, 1, 32).view(1, 1, 32, 1).expand(2, 1, 32, 32)
    target = 0.5 + 0.4 * torch.sin(6.0 * yy)
    observed = apply_epi_distortion(target, torch.full_like(target, 40.0), t_esp=0.5e-3)

    right = _epi_strategy(40.0).validation_step(observed, target)
    wrong = _epi_strategy(-40.0).validation_step(observed, target)
    assert float(right["val_beltrami_epi_residual"]) < 1e-5
    assert float(right["val_psnr"]) > float(wrong["val_psnr"])


def test_both_fmri_strategies_declare_an_inline_objective() -> None:
    from spectramr.infrastructure.training.strategies.fmri_kspace_strategies import (
        BeltramiEPIDistortionStrategy,
    )

    assert SpatiotemporalAdaptiveSFCReconStrategy.inline_losses == frozenset({"l1"})
    assert SpatiotemporalAdaptiveSFCReconStrategy.folds_image_losses is False
    assert BeltramiEPIDistortionStrategy.inline_losses == frozenset({"beltrami_epi_residual"})
    assert BeltramiEPIDistortionStrategy.folds_image_losses is False


def test_the_epi_residual_trains_at_its_declared_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """The arms declare beltrami_epi_residual at 1.0; a different weight must scale the term."""
    from spectramr.infrastructure.training.strategies.fmri_kspace_strategies import (
        BeltramiEPIDistortionStrategy,
    )

    def _init(self, env=None, **kwargs):
        self.loop_state = LoopState()
        self.config = types.SimpleNamespace(
            training=types.SimpleNamespace(), data=types.SimpleNamespace(phase_encode_axis=-1)
        )

    monkeypatch.setattr(BaseTrainingStrategy, "__init__", _init)
    monkeypatch.setattr(mod, "declared_loss_weights", lambda config: {"beltrami_epi_residual": 2.5})
    s = BeltramiEPIDistortionStrategy(env=None)
    s._loss_weight_table = weight_table({"beltrami_epi_residual": 2.5})
    assert s._live_loss_weight("beltrami_epi_residual") == 2.5
    assert s.phase_encode_axis == -1
    monkeypatch.setattr(mod, "declared_loss_weights", lambda config: {})
    with pytest.raises(ValueError, match="beltrami_epi_residual"):
        BeltramiEPIDistortionStrategy(env=None)


def test_epi_strategy_refuses_an_undeclared_phase_encode_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    from spectramr.infrastructure.training.strategies.fmri_kspace_strategies import (
        BeltramiEPIDistortionStrategy,
    )

    def _init(self, env=None, **kwargs):
        self.loop_state = LoopState()
        self.config = types.SimpleNamespace(
            training=types.SimpleNamespace(), data=types.SimpleNamespace(phase_encode_axis=None)
        )

    monkeypatch.setattr(BaseTrainingStrategy, "__init__", _init)
    monkeypatch.setattr(mod, "declared_loss_weights", lambda config: {"beltrami_epi_residual": 1.0})
    with pytest.raises(ValueError, match="phase_encode_axis"):
        BeltramiEPIDistortionStrategy(env=None)


# --- the echo spacing a simulated run played (t_esp: batch) ------------------


def _run(spacing: list[float], polarity: list[float]) -> dict[str, torch.Tensor]:
    return {"echo_spacing_s": torch.tensor(spacing), "phase_encode_polarity": torch.tensor(polarity)}


def test_the_echo_spacing_of_the_batch_is_the_one_warped_with() -> None:
    """Per item and signed, in training and in validation alike, over every volume of a run."""
    from spectramr.infrastructure.physics.epi_forward import apply_epi_distortion

    yy = torch.linspace(0, 1, 32).view(1, 1, 32, 1).expand(2, 3, 32, 32)
    target = 0.5 + 0.4 * torch.sin(6.0 * yy)
    field = torch.full((2, 1, 32, 32), 40.0)
    signed = torch.tensor([5e-4, -9e-4]).view(-1, 1, 1, 1)
    observed = apply_epi_distortion(target, field, t_esp=signed)
    for i, t_esp in enumerate((5e-4, -9e-4)):  # a batch of spacings is each one alone
        alone = apply_epi_distortion(target[i : i + 1], field[i : i + 1], t_esp=t_esp)
        torch.testing.assert_close(observed[i : i + 1], alone)

    s = _epi_strategy(40.0)
    s.t_esp = "batch"
    s.env.generator.forward = lambda x: torch.full_like(x[:, :1], 40.0)
    s._loss_weight_table = weight_table({"beltrami_epi_residual": 1.0})
    s.lambda_mu = 0.0
    batch = _run([5e-4, 9e-4], [1.0, -1.0])
    out = s._compute_losses_impl(observed, target, epoch=0, batch=batch)
    assert float(out["beltrami_epi_residual"]) < 1e-5
    graded = s.validation_step(observed, target, batch_data=batch)
    assert float(graded["val_beltrami_epi_residual"]) < 1e-5
    seen: dict = {}
    s._condition_probe = types.SimpleNamespace(observe=lambda **kw: seen.update(kw))
    s.validation_step(observed, target, batch_data=batch, batch_idx=3)
    assert seen["target"] is not target and seen["batch_index"] == 3
    torch.testing.assert_close(seen["prediction"], observed)  # the run the field predicts
    torch.testing.assert_close(seen["input_batch"], target)  # what no field predicts
    flipped = _run([5e-4, 9e-4], [-1.0, 1.0])
    wrong = s._compute_losses_impl(observed, target, epoch=0, batch=flipped)
    assert float(wrong["beltrami_epi_residual"]) > 0.01
    with pytest.raises(ValueError, match="echo_spacing_s"):
        s._compute_losses_impl(observed, target, epoch=0, batch={"input": observed})
    with pytest.raises(ValueError, match="echo_spacing_s"):
        s.validation_step(observed, target)
