"""A network with 0-d parameters and declared shard units under FSDP2, against one process."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from spectramr.infrastructure.distributed.fsdp_scalars import (
    lift_scalars,
    lifted_state,
    lowered_state,
)
from spectramr.infrastructure.distributed.fsdp_wrap import maybe_wrap_with_fsdp
from spectramr.infrastructure.distributed.mesh import build_parallel_mesh
from spectramr.infrastructure.distributed.pass_gather import gather_over_data_ranks
from spectramr.infrastructure.distributed.state_io import FSDPStateIO
from tests.utils.gloo_ranks import run_ranks


class Scaled(nn.Module):
    shard_blocks = ("blocks",)

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.blocks = nn.ModuleList(nn.Linear(6, 6) for _ in range(2))
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("statistic", torch.ones(3))  # stays a plain tensor under FSDP2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + self.scale * torch.tanh(block(x))
        return x


def _steps(
    model: nn.Module, optimizer: torch.optim.Optimizer, rank: int, world: int, n: int
) -> None:
    draw = torch.Generator().manual_seed(3)
    for _ in range(n):
        x = torch.randn(4, 6, generator=draw)[rank::world]
        model(x).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def _sharded(seed: int) -> nn.Module:
    fsdp = SimpleNamespace(
        enabled=True, sharding_strategy="full_shard", auto_wrap_policy="declared_blocks",
        transformer_layer_cls=[], min_num_params=1, cpu_offload=False, mixed_precision=None,
        reduce_dtype="float32",
    )  # fmt: skip
    axes = SimpleNamespace(non_dp_size=1, tensor=1, context=1, spatial=1, pipeline=1)
    parallel = SimpleNamespace(strategy="fsdp", fsdp=fsdp, mesh=axes)
    mesh = build_parallel_mesh(
        parallel, device_type="cpu", world_size=2, local_world_size=2
    ).device_mesh
    return maybe_wrap_with_fsdp(Scaled(seed), parallel, None, torch.device("cpu"), mesh=mesh)


def _adam(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(model.parameters(), lr=0.01)


def _run(rank: int, world: int) -> dict:
    io, model = FSDPStateIO(), _sharded(0)
    optimizer = _adam(model)
    _steps(model, optimizer, rank, world, 3)
    weights = io.model_state(model)
    moments = io.optimizer_state(model, optimizer)
    # Rank 0 alone holds the full state; on a resume every rank reads the file.
    weights, moments = gather_over_data_ranks((weights, moments))[0]
    again = _sharded(9)
    other = _adam(again)
    io.load_model_state(again, weights)
    io.load_optimizer_state(again, other, moments)
    for m, o in ((model, optimizer), (again, other)):
        _steps(m, o, rank, world, 2)
    return {
        "weights": weights, "moments": moments,
        "went_on": io.model_state(model), "resumed": io.model_state(again),
    }  # fmt: skip


def test_scalars_train_save_and_resume_as_in_one_process() -> None:
    got = run_ranks(_run)[0]
    model = Scaled(0)
    optimizer = _adam(model)
    _steps(model, optimizer, 0, 1, 3)
    Scaled().load_state_dict(got["weights"])  # the unsharded shapes
    for name, want in model.state_dict().items():
        torch.testing.assert_close(got["weights"][name], want, atol=1e-6, rtol=1e-5)
    moment = got["moments"]["state"]["scale"]["exp_avg"]
    torch.testing.assert_close(
        moment, optimizer.state[model.scale]["exp_avg"], atol=1e-6, rtol=1e-5
    )
    for name, want in got["went_on"].items():
        torch.testing.assert_close(got["resumed"][name], want, atol=0, rtol=0)


def test_a_tied_scalar_stays_tied_and_a_state_makes_the_round_trip() -> None:
    model = Scaled()
    model.tied = model.scale
    model.fixed = nn.Parameter(torch.tensor(2.0), requires_grad=False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert set(lift_scalars(model)) == {"scale", "tied", "fixed"}
    assert model.tied is model.scale and not model.fixed.requires_grad
    lowered = lowered_state(model, model.state_dict())
    assert all(
        lowered[k].shape == v.shape and torch.equal(lowered[k], v) for k, v in before.items()
    )
    assert all(lifted_state(model, lowered)[k].shape == (1,) for k in ("scale", "tied", "fixed"))
