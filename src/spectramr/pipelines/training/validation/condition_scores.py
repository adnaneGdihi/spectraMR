"""Per-cell scores of a pass, reduced over ranks, and the forgetting columns."""

from __future__ import annotations

import math
from typing import cast

import torch

from spectramr.core.parallel_groups import dp_world_size
from spectramr.data.plane.shard import ShardedOrder
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.condition_controller import ProbeScores
from spectramr.infrastructure.training.condition_lesion import lesion_adc
from spectramr.pipelines.training.validation.collectives import _all_reduce_val_metrics

__all__ = ["begin_condition_scores", "publish_condition_scores"]


def begin_condition_scores(strategy) -> None:
    probe = getattr(strategy, "_condition_probe", None)
    if probe is not None:
        probe.begin()


def _scores_a_share(pipeline, split: str) -> bool:
    """Whether each data-parallel rank scored its own share of ``split``; the test pass, and any
    with ``shard_across_ranks: false``, is scored whole by every rank."""
    return dp_world_size() > 1 and isinstance(pipeline.data_loaders[split].sampler, ShardedOrder)


def publish_condition_scores(
    strategy, pipeline, split: str, val_accum, val_finite, val_seen, val_samples
) -> None:
    """Runs on every rank, after the pass's own reduce has judged failed batches."""
    probe = getattr(strategy, "_condition_probe", None)
    if probe is None:
        return
    controller = probe.controller
    k, known = len(controller.reported), len(controller.cells)
    local = probe.sums.cpu() if probe.sums is not None else torch.zeros((k + 1, 3))
    flat = {f"{row:05d}.{col}": local[row, col] for row in range(k + 1) for col in range(3)}
    flat, _, _, _ = _all_reduce_val_metrics(flat, {}, {}, 0, getattr(pipeline, "device", None))
    sums = [[float(flat[f"{row:05d}.{col}"]) for col in range(3)] for row in range(k + 1)]
    if sums[k][2]:
        raise ValueError(f"{int(sums[k][2])} item(s) carried a condition_index outside 0..{k - 1}")
    if split == "val" and (away := sum(row[2] for row in sums[known:k])):
        raise ValueError(f"{int(away)} probe item(s) were scanned on a held-out scanner")
    y: list[float | None] = []
    for cell, (network, zero_filled, count) in zip(controller.reported, sums, strict=False):
        if not count:
            y.append(None)
            continue
        ratio = network / zero_filled if zero_filled else math.inf
        if not (math.isfinite(ratio) and ratio > 0):
            raise ValueError(
                f"condition score of {cell.name} is undefined: NMSE network {network / count}, "
                f"zero-filled input {zero_filled / count}."
            )
        y.append(math.log(ratio))
    # Every rank gathers; rank 0 holds the log.
    rows = probe.lesions.pass_rows(shared=_scores_a_share(pipeline, split))
    if rows and RankUtility.is_main_rank():
        controller.record_lesions(split, rows, lesion_adc(rows))
    if split != "val":
        controller.record_held_out(y)
        probe.scores = ProbeScores(split, ())
        return
    y = y[:known]
    if missing := [c.name for c, v in zip(controller.cells, y, strict=True) if v is None]:
        raise ValueError(
            f"no probe item scored for cell(s) {missing}: the probe set must cover every cell and "
            "the strategy must feed the condition probe (validation.loader.num_batches can cut it)."
        )
    probe.scores = ProbeScores(split, tuple(cast(list[float], y)))
    forgetting = controller.forgetting(y, probe.data_epoch)
    n = float(val_samples)
    for key, value in (
        ("val_forgetting_mean", sum(forgetting) / len(forgetting)),
        ("val_forgetting_worst", max(forgetting)),
    ):
        val_accum[key], val_finite[key], val_seen[key] = value * n, n, n
