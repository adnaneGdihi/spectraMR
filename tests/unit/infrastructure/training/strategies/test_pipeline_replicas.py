"""A multi-stage chain on two processes trains as on one, and its stages switch together."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.distributed.strategy_compat import check_strategy_for_parallel
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment
from spectramr.infrastructure.training.optimizers.amp_policy import AMPPolicy
from spectramr.infrastructure.training.strategies.pipeline_replicas import StageReplicas
from spectramr.infrastructure.training.strategies.pipeline_strategy import MultiTrainingStrategy
from tests.fixtures.self_supervised_batches import _ensure_logging_service
from tests.utils.gloo_ranks import run_ranks
from tests.utils.minimal_settings import minimal_settings_for

LOSS = {
    "policy": {"output_domain": "image"},
    "image_losses": [{"name": "l2", "weight": 1.0}],
    "reconstruction": {"warmup_iterations": 0},
}


def _settings(parallel: str = "none") -> TrainingSettings:
    base = minimal_settings_for("reconstruction").model_dump(exclude_unset=True)
    stages = [
        {"name": "a", "model_type": "standard_unet"},
        {
            "name": "b",
            "model_type": "standard_unet",
            "stage_config": {
                "optimization": {"optimizer": {"type": "sgd", "learning_rate": 0.05}},
                "early_stopping": {"enabled": True, "patience": 1, "metric": "val_l1"},
            },
        },
    ]
    base["training"] = {
        "strategy_class": "multi",
        "epochs": 1,
        "device": "cpu",
        "multi": {"stages": stages, "evaluate_intermediates": True},
    }
    base["losses"] = LOSS
    base["parallel"] = {"strategy": parallel}
    return TrainingSettings.model_validate(base)


def _chain(rank: int) -> MultiTrainingStrategy:
    """The real strategy with small stages, each rank from an initialisation of its own."""
    _ensure_logging_service()
    settings = _settings()
    torch.manual_seed(7 + rank)
    MultiTrainingStrategy._create_stage_model = lambda self, cfg, index=None: nn.Conv2d(
        1, 1, 3, padding=1
    )
    generator = nn.Conv2d(1, 1, 1)
    env = TrainingEnvironment.from_components(
        config=settings,
        models={"generator": generator},
        optimizers={"opt_g": torch.optim.SGD(generator.parameters(), lr=0.05)},
        device="cpu",
    )
    return MultiTrainingStrategy(env=env, device=torch.device("cpu"))


def _step(strategy: MultiTrainingStrategy, x: torch.Tensor, y: torch.Tensor) -> None:
    strategy.env.opt_g.zero_grad(set_to_none=True)
    loss = strategy._compute_losses_impl(x, y, 0)["g_total_loss"]
    AMPPolicy(enable_gradient_clipping=False).backward_and_step(
        loss, strategy.env.opt_g, strategy.env.generator, "generator", 0, "multi"
    )


def _weights(strategy: MultiTrainingStrategy) -> list[torch.Tensor]:
    return [p.detach().clone() for m in strategy.multi_stages.values() for p in m.parameters()]


def _train(rank: int, world: int) -> dict:
    strategy = _chain(rank)
    draw = torch.Generator().manual_seed(0)
    seen = []
    for step in range(6):
        x, y = torch.randn(2, 4, 1, 8, 8, generator=draw)
        _step(strategy, x[rank::world], y[rank::world])
        seen.append(_weights(strategy))
        if step in (1, 2):  # rank 1 alone would see an improvement and go on
            strategy.on_epoch_end(step, {"val_l1": 1.0 - rank * step})
    return {"weights": seen, "frozen": sorted(strategy._es_frozen)}


def test_two_processes_train_the_chain_as_one_does() -> None:
    (one,) = run_ranks(_train, world=1)
    two = run_ranks(_train, world=2)
    assert one["frozen"] == ["b"]
    for rank in two:
        assert rank["frozen"] == ["b"]
        for got, want in zip(rank["weights"], one["weights"], strict=True):
            for g, w in zip(got, want, strict=True):
                torch.testing.assert_close(g, w, atol=1e-6, rtol=1e-5)
    first, last = one["weights"][0], one["weights"][-1]
    assert not torch.equal(first[0], last[0])  # stage a trains to the end
    after_freeze = one["weights"][3]
    assert torch.equal(after_freeze[2], last[2])  # stage b does not


def _diverge(rank: int, world: int) -> str:
    params = [nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))]
    params[rank].grad = torch.ones(2)
    try:
        StageReplicas(SimpleNamespace()).average("b", params)
    except RuntimeError as exc:
        return str(exc)
    return ""


def test_ranks_that_trained_different_parameters_raise() -> None:
    assert all("different parameters" in message for message in run_ranks(_diverge))


def _statistics(rank: int, world: int) -> list[torch.Tensor]:
    model = nn.BatchNorm1d(2)
    replicas = StageReplicas(SimpleNamespace())
    model.weight.data.fill_(rank + 1.0)
    replicas.adopt(model)
    model(torch.randn(8, 2) + 10 * rank)
    still = nn.BatchNorm1d(2).eval()
    still.running_mean.fill_(rank)
    replicas.sync_buffers([model, still])
    assert float(still.running_mean[0]) == rank  # nothing moves it, so nothing is sent
    assert StageReplicas(None).active is False
    return [model.weight.detach().clone(), model.running_mean.clone()]


def test_weights_and_running_statistics_are_those_of_rank_zero() -> None:
    zero, one = run_ranks(_statistics)
    assert all(torch.equal(a, b) for a, b in zip(zero, one, strict=True))
    assert zero[0][0] == 1 and zero[1].abs().max() < 1


@pytest.mark.parametrize(
    "backend, refused",
    [("none", False), ("ddp", False), ("dp", True), ("deepspeed", True), ("fsdp", True)],
)
def test_only_ddp_runs_the_chain_on_several_devices(backend: str, refused: bool) -> None:
    parallel = SimpleNamespace(strategy=backend, deepspeed=SimpleNamespace(zero_stage=2))
    verdict = check_strategy_for_parallel(SimpleNamespace(parallel=parallel), MultiTrainingStrategy)
    assert verdict.refused is refused
