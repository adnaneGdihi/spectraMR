"""Unit tests for DIFFSirenStrategy fail-loud + iteration-threading contract.

The strategy's two distinctive terms (cross-contrast LNCC, SIREN PDE Laplacian)
were wrapped in bare ``except Exception`` that zeroed / dropped them on any
error, silently collapsing the arm to a plain reconstruction while smoke-PASSing
(pitfalls #9/#16). And the loss computer was handed ``kwargs.get("step", 0)`` —
a key the training loop never sets (it passes ``iteration``), freezing any
step-gated loss schedule at 0. These tests pin the fixed behaviour.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.training.loop_state import LoopState  # noqa: E402
from spectramr.infrastructure.training.strategies.diff_siren import (  # noqa: E402
    DIFFSirenStrategy,
)
from spectramr.infrastructure.training.strategies.engine.step import compute_step_losses  # noqa: E402
from tests.utils.weight_table_stub import weighted_computer  # noqa: E402


class _StubLossOutput:
    def __init__(self, total: torch.Tensor) -> None:
        self.total = total
        self.components: dict[str, torch.Tensor] = {}


class _RecordingLossComputer:
    def __init__(self, **weights: float) -> None:
        vars(self).update(vars(weighted_computer(**weights)))
        self.last_iteration: int | None = None

    def compute(self, *, pred, target, epoch, iteration, losses_dict):  # noqa: ANN001
        self.last_iteration = iteration
        return _StubLossOutput(pred.abs().mean())


class _IdentityModel:
    """No ``siren`` attribute -> the PDE branch is skipped."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.clone().requires_grad_(True)


def _strategy(lncc, weight: float = 1.0):
    s = DIFFSirenStrategy.__new__(DIFFSirenStrategy)
    s.loop_state = LoopState()
    s.device = torch.device("cpu")
    s.env = SimpleNamespace(losses={})
    s.model = _IdentityModel()
    s.loss_computer, s.config = _RecordingLossComputer(lncc=weight), None
    s._listed_losses = {"lncc": lncc}
    s.curriculum_switch_epoch = 10
    s.is_stage_2 = True
    return s


def test_iteration_threaded_from_loop_state() -> None:
    s = _strategy(lncc=lambda p, t: torch.tensor(0.0, requires_grad=True))
    s.loop_state = SimpleNamespace(iteration=77)
    x = torch.randn(1, 1, 8, 8)
    s._compute_losses_impl(x, x, epoch=0, batch=None)
    assert s.loss_computer.last_iteration == 77


def test_lncc_failure_propagates() -> None:
    """A raising LNCC must NOT be silently zeroed — the cross-contrast term is
    the strategy's distinctive objective."""

    def _boom(pred, target):
        raise RuntimeError("LNCC blew up")

    s = _strategy(lncc=_boom)
    x = torch.randn(1, 1, 8, 8)
    with pytest.raises(RuntimeError, match="LNCC"):
        s._compute_losses_impl(x, x, epoch=0, batch=None)


def test_lncc_success_contributes_to_total() -> None:
    s = _strategy(lncc=lambda p, t: (p - t).abs().mean())
    x = torch.randn(1, 1, 8, 8)
    out = s._compute_losses_impl(x, x, epoch=0, batch=None)
    assert "loss_lncc" in out
    assert "g_total_loss" in out
    assert out["g_total_loss"].requires_grad


def test_the_weighted_reconstruction_total_is_not_weighted_again(monkeypatch) -> None:
    """The computer's total is already weighted; ``lambda_l1`` (default 10) multiplied it again."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    settings = TrainingSettings.settings_from_dict(
        {
            "model": {"model_type": "unet"},
            "data": {"dataset_type": "synthetic"},
            "optimization": {},
            "logging": {},
            "losses": {
                "policy": {"output_domain": "image"},
                "image_losses": [
                    {"name": "mse", "weight": 1.0},
                    {"name": "lncc", "weight": 0.1, "kwargs": {"window_size": 9}},
                ],
            },
        }
    )
    model = _IdentityModel()
    env = SimpleNamespace(config=settings, generator=model, losses={"mse": torch.nn.MSELoss()})

    def _bare_init(self, env=None, device=None, **_kw):
        self.env, self.config, self.device = env, env.config, torch.device("cpu")

    monkeypatch.setattr(BaseTrainingStrategy, "__init__", _bare_init)
    s = DIFFSirenStrategy(env=env)
    s.loop_state = SimpleNamespace(iteration=2000, loss_weight_overrides={})
    pred_in, target = torch.randn(1, 1, 8, 8), torch.randn(1, 1, 8, 8)

    out = s._compute_losses_impl(pred_in, target, epoch=0)
    expected = torch.nn.functional.mse_loss(pred_in, target) + 0.1 * out["loss_lncc"]
    torch.testing.assert_close(out["g_total_loss"].detach(), expected.detach())
    assert s.curriculum_switch_epoch == 10


def test_total_is_reconstruction_plus_weighted_lncc() -> None:
    s = _strategy(lncc=lambda p, t: (p - t).abs().mean() + 1.0, weight=0.1)
    x = torch.randn(1, 1, 8, 8)
    out = s._compute_losses_impl(x, x, epoch=0, batch=None)
    assert torch.equal(out["g_total_loss"], out["loss_recon"] + 0.1 * out["loss_lncc"])


def test_the_step_runs_through_the_engine() -> None:
    assert DIFFSirenStrategy._compute_losses_impl is compute_step_losses
