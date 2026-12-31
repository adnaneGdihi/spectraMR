"""What a mapping network is handed, with and without a training strategy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies import multi_param_inputs as module
from spectramr.infrastructure.training.strategies.multi_param_inputs import (
    network_inputs,
    strategy_inputs,
)

CPU = torch.device("cpu")


def _batch(tr: float):
    return {"acquisition_params": [{"TR_ms": tr, "TE_ms": 15.0, "TI_ms": 0.0, "b_s_per_mm2": 0.0}]}


def test_a_strategy_keeps_the_first_table_and_the_function_reads_each(monkeypatch) -> None:
    monkeypatch.setattr(module, "protocols_of", lambda table: table[0]["TR_ms"])
    network = SimpleNamespace(reads_protocols=True)
    cfg = SimpleNamespace()
    assert [network_inputs(network, _batch(t), CPU, cfg)["protocols"] for t in (1.0, 2.0)] == [1, 2]
    strategy = SimpleNamespace(env=SimpleNamespace(generator=network), device=CPU, _mp_cfg=cfg)
    assert [strategy_inputs(strategy, _batch(t))["protocols"] for t in (1.0, 2.0)] == [1, 1]
    with pytest.raises(ValueError, match="the batch lacks them"):
        network_inputs(network, {}, CPU, cfg)


def test_a_network_that_reads_nothing_more_gets_nothing() -> None:
    assert network_inputs(SimpleNamespace(), _batch(1.0), CPU, SimpleNamespace()) == {}
