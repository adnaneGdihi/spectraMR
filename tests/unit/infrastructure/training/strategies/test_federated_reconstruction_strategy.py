"""FederatedReconstructionStrategy: key ``federated``, FedAvg / FedBN rounds, no DP."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pydantic
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from spectramr.config.schemas.training.federated import FederatedConfig
from spectramr.data.builders.multi_domain_loaders import build_balancer
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies import reconstruction
from spectramr.infrastructure.training.strategies.federated_reconstruction_strategy import (
    FederatedReconstructionStrategy,
)
from spectramr.infrastructure.training.strategies.federated_rounds import FederatedRoundController
from spectramr.infrastructure.training.strategies.mixins.dp_mixin import DPMixin
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.utils.minimal_settings import minimal_settings_for


class _Pairs(torch.utils.data.Dataset):
    def __init__(self, n: int, shift: float) -> None:
        self.n, self.shift = n, shift

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        x = torch.randn(3) + self.shift
        return {"input": x, "target": x}


def _strategy(monkeypatch, aggregation):
    sizes = {"a": 4, "b": 8}
    loaders = {k: DataLoader(_Pairs(n, i), batch_size=2) for i, (k, n) in enumerate(sizes.items())}
    train = build_balancer(loaders, "federated_blocks", None, 1)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 3))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    s = FederatedReconstructionStrategy.__new__(FederatedReconstructionStrategy)
    s.config = SimpleNamespace(
        training=SimpleNamespace(
            federated_config=FederatedConfig(
                num_clients=2, aggregation_strategy=aggregation, num_rounds=1
            ),
            max_iterations=None,
            epochs=1,
        ),
        data=SimpleNamespace(
            multi_domain=SimpleNamespace(
                enabled=True, balancing="federated_blocks", domains=list(sizes)
            )
        ),
        ema=SimpleNamespace(enabled=False),
    )
    val = SimpleNamespace(on_site=None)  # stands in for the per-site validation loader
    s.env = SimpleNamespace(generator=model, opt_g=opt, data_loaders={"train": train, "val": val})

    def _step(self, batch, *args, **kwargs):  # the parent step reduced to one SGD step
        opt.zero_grad(set_to_none=True)
        model(batch["input"]).pow(2).mean().backward()
        opt.step()
        return []

    monkeypatch.setattr(reconstruction.ReconstructionTrainingStrategy, "train_step", _step)
    return s, train, model


def _one_round(s, train, monkeypatch):
    seen = {}
    s._federated()
    aggregate = s._fed._aggregate
    monkeypatch.setattr(
        s._fed, "_aggregate", lambda: (seen.update(results=dict(s._fed.results)), aggregate())
    )
    for batch in train:
        s.train_step(batch, 0)
    return seen["results"]


def test_factory_resolves_federated_from_loaded_settings() -> None:
    settings = minimal_settings_for("federated")
    cls = TrainingStrategyFactory().get_strategy_class(settings)
    assert cls is FederatedReconstructionStrategy
    assert settings.training.federated_config == FederatedConfig()


def test_federated_is_reachable_from_a_cold_import() -> None:
    code = (
        "from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory as F;"
        "print(F.STRATEGY_CLASS_PATHS['federated'].rsplit('.', 1)[1])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "FederatedReconstructionStrategy"


def test_fed_avg_sets_the_global_weights_to_the_size_weighted_mean_and_adds_no_noise(
    monkeypatch,
) -> None:
    s, train, model = _strategy(monkeypatch, "fed_avg")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    results = _one_round(s, train, monkeypatch)
    w = {"a": 4 / 12, "b": 8 / 12}
    floats = [k for k, v in before.items() if v.is_floating_point()]
    for k in floats:
        torch.testing.assert_close(s._fed.global_state[k], sum(w[c] * results[c][k] for c in w))
    assert not all(torch.equal(s._fed.global_state[k], before[k]) for k in floats)
    assert not isinstance(s, DPMixin)
    assert not hasattr(s, "_fed_accountants")


def test_fed_bn_keeps_the_batch_norm_statistics_local(monkeypatch) -> None:
    s, train, _model = _strategy(monkeypatch, "fed_bn")
    results = _one_round(s, train, monkeypatch)
    local = s._fed.local_state
    assert set(local) == {"a", "b"}
    for site in local:
        torch.testing.assert_close(local[site]["1.running_mean"], results[site]["1.running_mean"])
    assert not torch.equal(local["a"]["1.running_mean"], local["b"]["1.running_mean"])
    w = {"a": 4 / 12, "b": 8 / 12}
    torch.testing.assert_close(
        s._fed.global_state["0.weight"], sum(w[c] * results[c]["0.weight"] for c in w)
    )


def test_an_unknown_aggregation_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        FederatedConfig(aggregation_strategy="fedavg")
    lin = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="not implemented"):
        FederatedRoundController(
            lin, torch.optim.SGD(lin.parameters(), lr=0.1), {"a": 1, "b": 1}, "fedavg"
        )


def test_an_arm_without_federated_config_raises(monkeypatch) -> None:
    def _init(self, *a, **k):
        self.config = SimpleNamespace(training=SimpleNamespace(federated_config=None))

    monkeypatch.setattr(reconstruction.ReconstructionTrainingStrategy, "__init__", _init)
    with pytest.raises(ConfigurationError, match="federated_config"):
        FederatedReconstructionStrategy()
