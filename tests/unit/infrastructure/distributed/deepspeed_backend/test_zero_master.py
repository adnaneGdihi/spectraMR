"""A KAN grid refit must survive the next optimizer step under DeepSpeed ZeRO.

The refit writes new knots and matching coefficients. ZeRO overwrites the module weights
with its own master copy at every step, which left old coefficients on the new knots.
"""

from __future__ import annotations

import os
import socket

import pytest
import torch
from torch import multiprocessing as mp

from spectramr.infrastructure.distributed.deepspeed_backend.runtime import deepspeed_available
from spectramr.infrastructure.distributed.deepspeed_backend.zero_master import write_to_zero_master
from spectramr.models.blocks.kan_layer import KANLayer

pytestmark = pytest.mark.unit

needs_deepspeed = pytest.mark.skipif(
    not deepspeed_available(), reason="needs the [deepspeed] extra"
)


def test_parameters_without_a_zero_mapping_are_left_alone() -> None:
    layer = KANLayer(3, 4)
    before = layer.spline_weight.detach().clone()
    assert write_to_zero_master([layer.spline_weight]) == 0
    assert torch.equal(layer.spline_weight, before)


def _refit_then_step(rank: int, world: int, port: int, stage: int, sync: bool, out: str) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        DS_ACCELERATOR="cpu",
        CUDA_VISIBLE_DEVICES="",
    )
    torch.set_num_threads(1)
    torch.manual_seed(0)
    import deepspeed

    torch.distributed.init_process_group("gloo")
    layer = KANLayer(3, 4, 5, 3)
    # lr 1e-9: the step itself moves nothing, so any change comes from the master copy.
    engine, *_ = deepspeed.initialize(
        model=layer,
        optimizer=torch.optim.AdamW(layer.parameters(), lr=1e-9),
        dist_init_required=False,
        config={
            "train_micro_batch_size_per_gpu": 4,
            "zero_optimization": {"stage": stage},
            "zero_allow_untested_optimizer": True,
        },
    )
    x = torch.randn(512, 3) * 0.25 + 0.3

    def step() -> None:
        engine.backward(engine(x).pow(2).mean())
        engine.step()

    step()
    old = layer.spline_weight.detach().clone()
    layer.update_grid_from_samples(x)
    refit = layer.spline_weight.detach().clone()
    if sync:
        write_to_zero_master([layer.spline_weight])
    step()
    after = layer.spline_weight.detach().clone()
    torch.save({"old": old, "refit": refit, "after": after}, f"{out}/{rank}.pt")
    torch.distributed.destroy_process_group()


def _run(tmp_path, stage: int, sync: bool, world: int) -> list[dict[str, torch.Tensor]]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_refit_then_step, args=(world, port, stage, sync, str(tmp_path)), nprocs=world)
    return [torch.load(tmp_path / f"{rank}.pt") for rank in range(world)]


@needs_deepspeed
@pytest.mark.parametrize(("stage", "world"), [(0, 1), (1, 1), (2, 1), (2, 2), (3, 1)])
def test_a_synced_refit_survives_the_next_step(tmp_path, stage: int, world: int) -> None:
    for got in _run(tmp_path, stage, True, world):
        assert not torch.allclose(got["refit"], got["old"], atol=1e-3)
        torch.testing.assert_close(got["after"], got["refit"], rtol=0, atol=1e-6)


@needs_deepspeed
def test_zero2_reverts_a_refit_that_is_not_synced(tmp_path) -> None:
    """The planted defect: if this fails, DeepSpeed changed and the sync may be unneeded."""
    (got,) = _run(tmp_path, 2, False, 1)
    torch.testing.assert_close(got["after"], got["old"], rtol=0, atol=1e-6)
