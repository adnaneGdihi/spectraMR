"""The EMA shadow under DeepSpeed ZeRO-2 blends whole parameters, on two CPU gloo ranks, fp32.

ZeRO-2 partitions gradients and optimizer state but leaves every rank holding whole
parameters after ``engine.step()``, which is what ``DeepSpeedCheckpointAdapter.ema_is_whole``
asserts when it lets a capture or a resume treat the shadow as a full-model state. Each rank
trains on its own batch, so a shadow that blended a partition, or blended before the
partitions were gathered back, would differ between ranks or from the recurrence below.
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
from torch import nn

from spectramr.infrastructure.distributed.deepspeed_backend.runtime import deepspeed_available

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not deepspeed_available(), reason="needs the [deepspeed] extra"),
    pytest.mark.skipif(
        not torch.distributed.is_available(), reason="torch.distributed is unavailable"
    ),
]

WORLD = 2
STEPS = 3
DECAY = 0.5


def _net() -> nn.Module:
    # ~1.1k parameters against 700-element buckets: both ranks own a partition.
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 16))


def _worker(rank: int, store: str) -> None:
    import torch.distributed as dist

    from tests.unit.infrastructure.distributed import _gradient_conflict_parity as parity

    parity.use_cpu_deepspeed(rank)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=WORLD)
    try:
        from spectramr.core.module_utils import unwrap_model
        from spectramr.infrastructure.distributed.checkpoint_adapters_deepspeed import (
            DeepSpeedCheckpointAdapter,
        )
        from spectramr.infrastructure.distributed.deepspeed_backend.config_builder import (
            build_deepspeed_config,
        )
        from spectramr.infrastructure.distributed.deepspeed_backend.runtime import (
            initialize_deepspeed_engine,
        )
        from spectramr.infrastructure.optimization.ema import ModelEma

        net = _net()
        init = {k: v.detach().clone() for k, v in net.state_dict().items()}
        # Built on the bare module before wrapping, as ModelBuilder.build_ema does.
        ema = ModelEma(net, decay=DECAY, warmup=False)
        engine, _, _ = initialize_deepspeed_engine(
            model=net,
            optimizer=torch.optim.Adam(net.parameters(), lr=1e-2),
            lr_scheduler=None,
            config=build_deepspeed_config(parity.ds_settings(2, 1)),
        )
        assert engine.zero_optimization_stage() == 2
        assert DeepSpeedCheckpointAdapter().ema_is_whole({"generator": engine})

        expected = {k: v.clone() for k, v in init.items()}
        generator = torch.Generator().manual_seed(100 + rank)
        for _ in range(STEPS):
            x = torch.randn(2, 16, generator=generator)
            engine.backward(engine(x).pow(2).mean())
            engine.step()
            live = unwrap_model(engine).state_dict()
            for key, value in live.items():
                assert value.shape == init[key].shape, key
                gathered = [torch.empty_like(value) for _ in range(WORLD)]
                dist.all_gather(gathered, value.detach().contiguous())
                assert torch.equal(gathered[0], gathered[1]), f"{key} differs between ranks"
                expected[key] = DECAY * expected[key] + (1.0 - DECAY) * value.detach()
            ema.update(unwrap_model(engine))
            shadow = ema.module.state_dict()
            for key, value in expected.items():
                torch.testing.assert_close(shadow[key], value, rtol=1e-6, atol=1e-7)

        moved = any(
            not torch.equal(v, init[k]) for k, v in unwrap_model(engine).state_dict().items()
        )
        assert moved, "the engine never stepped, so the comparison above proves nothing"
    finally:
        dist.destroy_process_group()


def test_zero2_ema_shadow_is_the_ema_of_whole_parameters() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(
            _worker, args=(os.path.join(tmp, "store"),), nprocs=WORLD, join=True
        )
