"""AdversarialMixin: the per-step metrics accessor must not sync (#707).

This was the clearest of the three -- an explicit `.detach().item()` per key,
directly beneath closures that store on-device with a "no sync: NN#9" comment.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.training.strategies.mixins.adversarial import (  # noqa: E402
    AdversarialMixin,
)


def test_get_last_metrics_does_not_sync_the_gpu(no_gpu_sync):
    no_gpu_sync(AdversarialMixin.get_last_metrics)


def test_get_last_metrics_on_a_strategy_that_published_nothing(empty_metrics_is_safe):
    empty_metrics_is_safe(AdversarialMixin.get_last_metrics)


def test_set_critic_trainable_toggles_every_parameter_and_ignores_non_modules():
    from spectramr.infrastructure.training.strategies.mixins.adversarial import (
        set_critic_trainable,
    )

    critic = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    set_critic_trainable(critic, False)
    assert not any(p.requires_grad for p in critic.parameters())
    set_critic_trainable(critic, True)
    assert all(p.requires_grad for p in critic.parameters())
    set_critic_trainable(None, False)  # no critic configured: nothing to freeze


def test_the_generator_closure_keeps_the_critic_rows():
    """A generator closure that assigns fresh step metrics must not empty the ``d_*`` columns."""
    from types import SimpleNamespace

    import torch

    from spectramr.infrastructure.training.strategies.mixins.adversarial import (
        run_keeping_critic_metrics,
    )

    strategy = SimpleNamespace(
        _last_step_metrics={"d_total_loss": torch.tensor(2.0), "d_real_loss": torch.tensor(1.0)}
    )

    def generator_closure():
        strategy._last_step_metrics = {"g_total_loss": torch.tensor(3.0)}
        return torch.tensor(3.0)

    assert run_keeping_critic_metrics(strategy, generator_closure).item() == 3.0
    assert set(strategy._last_step_metrics) == {"d_total_loss", "d_real_loss", "g_total_loss"}
