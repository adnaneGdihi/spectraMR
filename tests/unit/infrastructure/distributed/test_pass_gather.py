"""Lesion scores of a two-rank pass equal those of one process, also with uneven shares."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch.utils.data import DataLoader, SequentialSampler

from spectramr.data.plane.shard import EpochShare, ShardedOrder
from spectramr.infrastructure.distributed.pass_gather import (
    gather_over_data_ranks,
    sum_over_data_ranks,
)
from spectramr.infrastructure.training.condition_probe import ConditionProbe
from spectramr.infrastructure.training.strategies.course_objective import CourseObjective
from spectramr.infrastructure.training.strategies.multi_param_mapping_strategy import (
    OneShotMultiParameterStrategy,
)
from spectramr.pipelines.training.validation.condition_scores import publish_condition_scores
from tests.utils.gloo_ranks import run_ranks

ITEMS = 5


class _Items(torch.utils.data.Dataset):
    """Item ``i`` of patient ``p<i>``; patient 2 is healthy, and only patient 1's Dice is imperfect."""

    def __len__(self) -> int:
        return ITEMS

    def __getitem__(self, i: int) -> dict[str, Any]:
        lesion = torch.zeros(1, 4, 4)
        lesion[:, : i + 1, :2] = float(i != 2)
        target = torch.full((1, 4, 4), 1.0 + i)
        return {
            "target": target,
            "prediction": target * (1.0 + 0.1 * (i + 1)),
            "logits": 2 * lesion - 1 + 2 * float(i == 1),
            "lesion_mask": lesion,
            "scale": torch.tensor(1.0),
            "b_values": torch.tensor(1000.0 * (i % 2)),
            "subject_id": f"p{i // 2}",
            "contrast": f"dwi_{i % 2}",
            "condition_index": torch.tensor(i % 2),
        }


def _score(rank: int, world: int, shared: bool, skip: tuple[int, ...] = ()) -> dict[str, Any]:
    items = _Items()
    order = SequentialSampler(items)
    sampler = ShardedOrder(order, EpochShare(rank, world, pad=False)) if shared else order
    loader = DataLoader(items, batch_size=2, sampler=sampler)
    log: dict[str, Any] = {}
    cells = [SimpleNamespace(name=n, preset=n) for n in "ab"]
    controller = SimpleNamespace(
        cells=cells,
        reported=cells,
        forgetting=lambda y, epoch: [0.0],
        record_lesions=lambda split, rows, adc: log.update(rows=rows, adc=adc),
    )
    s = object.__new__(OneShotMultiParameterStrategy)
    s._agent, s._course = None, CourseObjective.__new__(CourseObjective)
    s._course.reset()
    s._condition_probe = ConditionProbe(cast(Any, controller))
    for index, batch in enumerate(loader):
        s._condition_probe.observe(
            prediction=batch["prediction"],
            input_batch=batch["target"] * 2,
            target=batch["target"],
            batch_data=batch,
            batch_index=index,
        )
        if rank in skip:
            continue
        s._count_lesion(batch["logits"], batch["lesion_mask"])
        found, true = batch["logits"] > 0, batch["lesion_mask"] > 0.5
        s._course._count(
            "model", found, true, error=batch["target"], regions=(batch["lesion_mask"],)
        )
    pipeline = SimpleNamespace(device="cpu", data_loaders={"val": loader})
    accum: dict[str, float] = {}
    publish_condition_scores(s, pipeline, "val", accum, {}, {}, ITEMS)
    return {"log": log, "scores": s._condition_probe.scores, "columns": s.finalize_validation()}


def test_two_uneven_shares_report_the_scores_of_one_process() -> None:
    whole = _score(0, 1, False)
    assert len(whole["log"]["rows"]) == ITEMS - 1 and 0 < whole["columns"]["val_lesion_dice"] < 1
    first, second = run_ranks(_score, True)
    assert second["log"] == {}  # rank 0 holds the log
    assert first["log"]["rows"] == whole["log"]["rows"]
    assert first["log"]["adc"] == whole["log"]["adc"]
    assert first["scores"].y == pytest.approx(whole["scores"].y)
    for part in (first, second):
        assert part["columns"] == pytest.approx(whole["columns"])


def test_a_pass_every_rank_scores_whole_is_not_counted_twice() -> None:
    whole = _score(0, 1, False)
    first, _ = run_ranks(_score, False)
    assert first["log"]["rows"] == whole["log"]["rows"]
    assert first["columns"] == pytest.approx(whole["columns"])


def test_a_rank_without_a_lesion_label_still_joins() -> None:
    first, second = run_ranks(_score, True, (1,))
    assert first["columns"] == second["columns"]
    assert math.isfinite(second["columns"]["val_lesion_dice"])


def test_one_process_keeps_its_own_counts() -> None:
    assert gather_over_data_ranks("a") == ["a"]
    assert sum_over_data_ranks({"n": torch.tensor([1, 2])}) == {"n": [1, 2]}
