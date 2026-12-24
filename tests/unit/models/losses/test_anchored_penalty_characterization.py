"""Green pins of the code the anchored penalty replaces or follows (SPEC-LIFECYCLE-001 F5-F7)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.models.generators.continual_learning_unet import ContinualLearningUNet
from spectramr.models.losses.lipschitz_penalty import LipschitzSpectralPenalty
from spectramr.models.registry import get_model_class


def _task_model() -> ContinualLearningUNet:
    """A real ContinualLearningUNet whose generator is swapped for a tiny linear map."""
    model = ContinualLearningUNet()
    model.generator = nn.Linear(2, 2)
    model.ewc_lambda.fill_(1.0)
    loader = [(torch.randn(4, 2), torch.randn(4, 2))]
    model.store_fisher_and_params(loader, torch.device("cpu"))
    return model


# Rewritten on purpose: this pinned the defect (no grad_fn); it now pins the fix.
def test_ewc_loss_carries_a_gradient_to_the_live_parameters() -> None:
    model = _task_model()
    with torch.no_grad():
        model.generator.weight.add_(1.0)
    loss = model.ewc_loss()
    assert loss.item() > 0.0
    assert loss.requires_grad
    loss.backward()
    assert model.generator.weight.grad.abs().sum() > 0


def test_ewc_loss_without_a_fisher_raises() -> None:
    with pytest.raises(RuntimeError, match="no Fisher"):
        ContinualLearningUNet().ewc_loss()


def test_ewc_loss_follows_the_optimiser_back_toward_the_anchor() -> None:
    model = _task_model()
    with torch.no_grad():
        model.generator.weight.add_(1.0)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    before = model.ewc_loss().item()
    for _ in range(3):
        opt.zero_grad()
        model.ewc_loss().backward()
        opt.step()
    assert model.ewc_loss().item() < before


def test_the_continual_learning_unet_is_registered() -> None:
    assert get_model_class("continual_learning_unet") is ContinualLearningUNet


def test_the_lipschitz_penalty_raises_without_model() -> None:
    with pytest.raises(ValueError, match=r"needs the live nn\.Module via model="):
        LipschitzSpectralPenalty()(torch.zeros(1), torch.zeros(1))


class _StatefulLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("w", torch.zeros(3))

    def loss_state_dict(self) -> dict[str, torch.Tensor]:
        return {"w": self.w.clone()}

    def load_loss_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.w.copy_(state["w"])


class _Owner(BaseTrainingStrategy):
    def _compute_losses_impl(self, *args, **kwargs):  # pragma: no cover - stub
        return {}


def _owner() -> _Owner:
    host = object.__new__(_Owner)
    host.env = SimpleNamespace(
        generator=nn.Linear(2, 2), discriminator=None, losses={"s": _StatefulLoss()}
    )
    return host


def test_a_stateful_loss_round_trips_through_the_strategy_state() -> None:
    src, dst = _owner(), _owner()
    src.env.losses["s"].w.add_(torch.tensor([1.0, 2.0, 3.0]))
    state = src.strategy_state_dict()
    dst.check_strategy_state(state)
    dst.load_strategy_state_dict(state)
    assert torch.equal(dst.env.losses["s"].w, torch.tensor([1.0, 2.0, 3.0]))
