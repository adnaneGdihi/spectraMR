"""Tests for ``BetaVAEGANStrategy`` — the β-TC term on the generator objective.

The term arrives as an own term of the step the generator closure runs. The strategy is built with ``__new__`` and a fake
generator so the GAN machinery is not needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.training.loop_state import LoopState  # noqa: E402
from spectramr.infrastructure.training.strategies import gan as gan_mod  # noqa: E402
from spectramr.infrastructure.training.strategies.betavaegan_strategy import (  # noqa: E402
    BetaVAEGANStrategy,
)
from spectramr.models.losses.computers.base import LossOutput  # noqa: E402


class _FakeGen(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def beta_tc_term(self, x: torch.Tensor) -> torch.Tensor:
        self.seen.append(x)
        return torch.tensor(2.0, requires_grad=True)


class _PlainGen(torch.nn.Module):
    """No beta_tc_term."""


def _make_strategy(generator, weight: float = 1.0) -> BetaVAEGANStrategy:
    s = BetaVAEGANStrategy.__new__(BetaVAEGANStrategy)
    s.env = SimpleNamespace(generator=generator)
    s.config = SimpleNamespace(
        training=SimpleNamespace(
            gan=SimpleNamespace(beta_tc_weight=weight), enforce_output_range=False
        )
    )
    s.loop_state = LoopState()
    s.loss_computer = SimpleNamespace(
        compute_generator_loss=lambda **_: LossOutput(total=torch.tensor(1.0), components={})
    )
    s._last_step_metrics = {}
    s._compute_training_metrics = lambda **_: {}
    return s


@pytest.mark.parametrize("weight", [0.5, 0.0])
def test_the_generator_objective_adds_the_weighted_term_of_its_input(weight: float) -> None:
    """The column stays the unweighted term, at weight 0 too."""
    gen = _FakeGen()
    s = _make_strategy(gen, weight=weight)
    x = torch.randn(2, 1, 16, 16)
    total = s._train_generator_step(x, x, torch.nn.Identity(), 0, 0)()
    assert gen.seen[0] is x
    assert torch.isclose(total, torch.tensor(1.0 + weight * 2.0))
    assert s._last_step_metrics["loss_beta_tc"] == 2.0


def test_generator_without_beta_tc_term_raises(monkeypatch) -> None:
    monkeypatch.setattr(gan_mod.GANTrainingStrategy, "__init__", lambda self, *a, **k: None)
    s = BetaVAEGANStrategy.__new__(BetaVAEGANStrategy)
    s.env = SimpleNamespace(generator=_PlainGen())
    with pytest.raises(TypeError, match="beta_tc_term"):
        BetaVAEGANStrategy.__init__(s)


def test_declares_no_parallel_backend() -> None:
    """beta_tc_term runs outside the wrapped forward, so no parallel backend is declared safe."""
    assert BetaVAEGANStrategy.parallel_compat == frozenset()


def test_the_strategy_defines_no_loss_impl_override_of_its_own() -> None:
    from spectramr.infrastructure.training.strategies.betavaegan_strategy import (
        BetaVAEGANStrategy,
    )

    assert "_compute_losses_impl" not in vars(BetaVAEGANStrategy)
