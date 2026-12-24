"""Sharded validation: every sample is scored exactly once, and FSDP/ZeRO-3 refuse to shard.

The gloo case runs the production reduction (``pipelines.train._all_reduce_val_metrics``)
on two CPU ranks over an uneven split, so a per-rank mean average would be caught.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.unit]

WORLD = 2
VALUES = [1.0, 1.0, 4.0]  # mean 2.0; rank 0 gets (1, 4) and rank 1 gets (1)


def _loader(n: int, batch_size: int = 2):
    from torch.utils.data import DataLoader, TensorDataset

    return DataLoader(TensorDataset(torch.arange(n, dtype=torch.float64)), batch_size=batch_size)


def _indices(loader) -> list[int]:
    return [int(v) for batch in loader for v in batch[0].tolist()]


def test_shards_cover_dataset_exactly_once() -> None:
    from spectramr.data.eval_sampler import ShardedEvalSampler

    for n in range(0, 12):
        for world in range(1, 5):
            shards = [list(ShardedEvalSampler(n, rank=r, num_replicas=world)) for r in range(world)]
            flat = sorted(i for shard in shards for i in shard)
            assert flat == list(range(n)), (n, world)
            assert [len(s) for s in shards] == [
                len(ShardedEvalSampler(n, rank=r, num_replicas=world)) for r in range(world)
            ]


def test_val_rewrap_does_not_pad() -> None:
    from spectramr.data.builders.data_loader_builder import wrap_with_distributed_sampler

    # 5 samples over 2 ranks: a DistributedSampler would repeat one index to make 3 + 3.
    shards = [
        _indices(
            wrap_with_distributed_sampler(
                _loader(5), shuffle=False, num_replicas=WORLD, rank=r, seed=0, evaluation=True
            )
        )
        for r in range(WORLD)
    ]
    assert sorted(shards[0] + shards[1]) == list(range(5))


def test_evaluation_rejects_shuffle() -> None:
    from spectramr.data.builders.data_loader_builder import wrap_with_distributed_sampler

    with pytest.raises(ValueError, match="shuffle"):
        wrap_with_distributed_sampler(
            _loader(4), shuffle=True, num_replicas=WORLD, rank=0, seed=0, evaluation=True
        )


def test_fsdp_refuses_sharded_validation() -> None:
    from spectramr.config.schemas.validation import refuse_sharded_validation
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.distributed.strategies import DeepSpeedStrategy, FSDPStrategy
    from spectramr.infrastructure.distributed.strategy_registry import ParallelContext

    # Config level: the audit and the loader both see the same predicate.
    with pytest.raises(ValueError, match="shard_across_ranks"):
        refuse_sharded_validation("fsdp", None, shard_across_ranks=True)
    with pytest.raises(ValueError, match="shard_across_ranks"):
        refuse_sharded_validation("deepspeed", 3, shard_across_ranks=True)
    refuse_sharded_validation("deepspeed", 2, shard_across_ranks=True)  # ZeRO-2 forward is local
    refuse_sharded_validation("fsdp", None, shard_across_ranks=False)

    cfg: dict[str, Any] = {
        "data": {"train_path": "/tmp/train", "val_path": "/tmp/val", "loader": {"batch_size": 2}},
        "optimization": {"optimizer": {"learning_rate": 1e-4}},
        "logging": {},
        "model": {"model_type": "unet"},
        "parallel": {"strategy": "fsdp", "fsdp": {"enabled": True}},
    }
    with pytest.raises(ValueError, match="shard_across_ranks"):
        TrainingSettings(**cfg)
    cfg["validation"] = {"loader": {"shard_across_ranks": False}}
    TrainingSettings(**cfg)

    # Build level: the strategies refuse before any loader is wrapped.
    loaders = {"val": _loader(4)}
    sharded = SimpleNamespace(
        config=SimpleNamespace(
            run=SimpleNamespace(seed=0),
            validation=SimpleNamespace(loader=SimpleNamespace(shard_across_ranks=True)),
        ),
        device=torch.device("cpu"),
        parallel=SimpleNamespace(
            strategy="fsdp", deepspeed=SimpleNamespace(zero_stage=2), mesh=None
        ),
        mesh=None,
    )
    with pytest.raises(ValueError, match="shard_across_ranks"):
        FSDPStrategy().prepare_data_loaders(loaders, ParallelContext(**sharded.__dict__))
    sharded.parallel.strategy = "deepspeed"
    sharded.parallel.deepspeed.zero_stage = 3
    with pytest.raises(ValueError, match="shard_across_ranks"):
        DeepSpeedStrategy().prepare_data_loaders(loaders, ParallelContext(**sharded.__dict__))


def _worker(rank: int, store: str) -> None:
    import torch.distributed as dist

    from spectramr.data.builders.data_loader_builder import wrap_with_distributed_sampler
    from spectramr.pipelines.training.validation.collectives import _all_reduce_val_metrics

    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=WORLD)
    try:
        from torch.utils.data import DataLoader, TensorDataset

        loader = DataLoader(TensorDataset(torch.tensor(VALUES, dtype=torch.float64)), batch_size=1)
        shard = wrap_with_distributed_sampler(
            loader, shuffle=False, num_replicas=WORLD, rank=rank, seed=0, evaluation=True
        )
        local = [float(v) for batch in shard for v in batch[0].tolist()]
        accum, finite, _, weight = _all_reduce_val_metrics(
            {"mse": sum(local)},
            {"mse": float(len(local))},
            {"mse": float(len(local))},
            len(local),
            torch.device("cpu"),
        )
        assert weight == len(VALUES)
        assert accum["mse"] / finite["mse"] == pytest.approx(2.0)
    finally:
        dist.destroy_process_group()


def test_gloo_two_rank_mean_is_true_mean_on_uneven_split(tmp_path) -> None:
    import torch.multiprocessing as mp

    store = str(tmp_path / "store")
    mp.spawn(_worker, args=(store,), nprocs=WORLD, join=True)


def test_limited_shards_the_first_indices_and_restores_on_exit() -> None:
    from spectramr.data.eval_sampler import ShardedEvalSampler

    for world in range(1, 5):
        samplers = [ShardedEvalSampler(11, rank=r, num_replicas=world) for r in range(world)]
        for cap in (0, 1, 3, 6, 50):
            covered = []
            for sampler in samplers:
                with sampler.limited(cap):
                    covered += list(sampler)
                    assert len(sampler) == len(list(sampler))
            assert sorted(covered) == list(range(min(cap, 11))), (world, cap)
        assert sorted(i for s in samplers for i in s) == list(range(11))
    with pytest.raises(ValueError, match="non-negative"), ShardedEvalSampler(
        3, rank=0, num_replicas=1
    ).limited(-1):
        pass
