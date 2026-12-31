"""Save and resume under FSDP2 of a shadow with 0-d parameters and of optimizers without moments."""

from __future__ import annotations

import copy

import pytest
import torch

from spectramr.infrastructure.distributed.fsdp_wrap import shard_like
from spectramr.infrastructure.distributed.pass_gather import gather_over_data_ranks
from spectramr.infrastructure.distributed.state_io import FSDPStateIO
from spectramr.infrastructure.optimization.ema import ModelEma
from tests.unit.infrastructure.distributed.test_fsdp_scalars import Scaled, _adam, _sharded, _steps
from tests.utils.gloo_ranks import run_ranks


def _shadowed(seed: int) -> tuple[torch.nn.Module, ModelEma]:
    ema = ModelEma(copy.deepcopy(Scaled(seed)), decay=0.5, device="cpu", warmup=False)
    model = _sharded(seed)
    shard_like(ema.module, model)
    return model, ema


def _ema_run(rank: int, world: int) -> dict:
    model, ema = _shadowed(0)
    optimizer = _adam(model)
    for _ in range(3):
        _steps(model, optimizer, rank, world, 1)
        ema.update(model)
    saved = gather_over_data_ranks(ema.shadow_state_dict())[0]
    _, again = _shadowed(9)
    again.load_shadow_state_dict(saved)
    return {"saved": saved, "resumed": again.shadow_state_dict()}


def test_a_shadow_with_a_scalar_is_saved_and_resumed() -> None:
    got = run_ranks(_ema_run)[0]
    model = Scaled(0)
    ema = ModelEma(copy.deepcopy(model), decay=0.5, device="cpu", warmup=False)
    optimizer = _adam(model)
    for _ in range(3):
        _steps(model, optimizer, 0, 1, 1)
        ema.update(model)
    want = ema.shadow_state_dict()
    assert got["saved"].keys() == want.keys() and got["saved"]["scale"].shape == ()
    for name, value in want.items():
        torch.testing.assert_close(got["saved"][name], value, atol=1e-6, rtol=1e-5)
        assert torch.equal(got["resumed"][name], got["saved"][name])


def _optimizer_state(io: FSDPStateIO, model, optimizer) -> dict:
    return gather_over_data_ranks(io.optimizer_state(model, optimizer))[0]


def _refusal(io: FSDPStateIO, model, state: dict) -> str:
    try:
        io.load_optimizer_state(model, _adam(model), state)
    except ValueError as exc:
        return str(exc)
    return ""


def _frozen_run(rank: int, world: int) -> dict:
    io, frozen, live = FSDPStateIO(), _sharded(0).requires_grad_(False), _sharded(0)
    empty = _optimizer_state(io, frozen, _adam(frozen))
    full = _optimizer_state(io, live, _adam(live))
    resumed = _adam(frozen)
    resumed.param_groups[0]["lr"] = 1.0
    io.load_optimizer_state(frozen, resumed, empty)
    plain = torch.optim.SGD(live.parameters(), lr=0.3)
    plain_state = _optimizer_state(io, live, plain)
    plain.param_groups[0]["lr"] = 1.0
    io.load_optimizer_state(live, plain, plain_state)
    return {
        "moments": (len(empty["state"]), len(full["state"]), len(plain_state["state"])),
        "rates": (resumed.param_groups[0]["lr"], plain.param_groups[0]["lr"]),
        "refused": (_refusal(io, live, empty), _refusal(io, frozen, full)),
    }


def test_an_optimizer_without_moments_resumes_and_a_mismatch_raises() -> None:
    for got in run_ranks(_frozen_run):
        assert got["moments"] == (0, len(list(Scaled().parameters())), 0)
        assert got["rates"] == pytest.approx((0.01, 0.3))
        assert "holds no optimizer moments" in got["refused"][0]
        assert "no parameter of this run's optimizer trains" in got["refused"][1]
