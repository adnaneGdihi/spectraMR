"""Cross-rank sample gathering for the KAN grid refit."""

from __future__ import annotations

import torch


def _gather_samples_across_ranks(x_flat: torch.Tensor) -> torch.Tensor:
    """Make every rank fit the grid to the same sample set.

    ``update_grid_from_samples`` re-fits knots AND solves least-squares for the
    matching coefficients. Run per-rank on a ``DistributedSampler`` shard, each
    rank solves a different (grid, coefficient) pair; DDP then broadcasts
    ``grid`` -- a persistent buffer -- from rank 0 while ``spline_weight`` is a
    parameter that is not re-broadcast, so the pair that was solved together is
    split apart and the gate function every rank evaluates is one nobody fitted.

    Gathering here rather than broadcasting the result keeps the fit
    deterministic and identical on every rank without depending on which rank
    happens to be authoritative. Ranks are truncated to the global minimum count
    so the all-gather is shape-safe.
    """
    from spectramr.core.parallel_groups import dp_group, dp_world_size

    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized() or dp_world_size() < 2:
        return x_flat
    # Over the data-parallel group: the grid is fitted to the batches each replica saw.
    group = dp_group()
    counts = torch.tensor([x_flat.shape[0]], device=x_flat.device)
    dist.all_reduce(counts, op=dist.ReduceOp.MIN, group=group)
    n = int(counts.item())
    if n == 0:
        return x_flat
    local = x_flat[:n].contiguous()
    buckets = [torch.empty_like(local) for _ in range(dp_world_size())]
    dist.all_gather(buckets, local, group=group)
    return torch.cat(buckets, dim=0)
