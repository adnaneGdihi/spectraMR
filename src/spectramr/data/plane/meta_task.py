"""``MetaLearningDataset`` over any plane dataset.

Task ``t`` of pass ``p`` draws its acceleration and its distinct base items from the stream keyed
by (run seed, loader role, ``t``, ``p``) (``draws.stream_seed``). The pass index is in the key on
purpose: the owner draws a new task at every call, so a key without it would serve the same
``tasks_per_epoch`` tasks for the whole run. The draws are the owner's in distribution only.
Each base item is fetched in a scope of its own, so two items do not share their random transforms'
draws. The masked input is the stage ``project.meta_task``; this module draws and stacks.

An item is flat: ``support_input``, ``support_target``, ``query_input``, ``query_target``
(``(S, C, H, W, D)``) and, when the task has an acceleration, the float64 scalar ``acceleration``.
``MetaLearningTrainingStrategy`` reads ``input``/``target`` and cannot take this layout.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.project.meta_task import MetaTaskUndersample
from spectramr.data.plane_spec.errors import PlaneRefused

__all__ = ["MetaTaskDataset", "refuse_queue"]

DRAW_OPERATION = "MetaTask.draw"


class MetaTaskDataset(Dataset):
    def __init__(
        self,
        base: Any,
        *,
        support_size: int,
        query_size: int,
        tasks_per_epoch: int,
        task_params: dict[str, Any] | None = None,
    ) -> None:
        params = dict(task_params or {})
        unknown = sorted(set(params) - set(native.plane_meta_task_params()))
        if unknown:
            raise ValueError(
                f"meta_learning.task_params has no key {unknown[0]!r}; the plane serves "
                f"{sorted(native.plane_meta_task_params())}"
            )
        options = {
            "support_size": support_size,
            "query_size": query_size,
            "tasks_per_epoch": tasks_per_epoch,
            "acceleration_factors": list(params.get("acceleration_factors", [])),
        }
        self._task = native.plane_meta_task_check(options)
        self.options = options
        self.base = base
        self._n_base = len(base)
        need = self._task[0] + self._task[1]
        if need > self._n_base:
            raise ValueError(
                f"MetaTask needs support_size + query_size = {need} distinct base items, but the "
                f"base dataset has {self._n_base}"
            )
        self._stages: dict[float | None, MetaTaskUndersample] = {}

    @classmethod
    def from_config(cls, base: Any, config: Any) -> MetaTaskDataset:
        """``base`` under a ``MetaLearningConfigSchema``."""
        return cls(
            base,
            support_size=config.support_size,
            query_size=config.query_size,
            tasks_per_epoch=config.tasks_per_epoch,
            task_params=config.task_params,
        )

    def __len__(self) -> int:
        return self._task[2]

    def _draw(self) -> tuple[float | None, list[int], list[int]]:
        seed = draws.stream_seed(DRAW_OPERATION)
        return native.plane_meta_task_draw(seed, self._task, self._n_base)

    def _stage(self, acceleration: float | None) -> MetaTaskUndersample:
        stage = self._stages.get(acceleration)
        if stage is None:
            stage = self._stages[acceleration] = MetaTaskUndersample(acceleration)
        return stage

    def _fetch(self, indices: list[int], stage: MetaTaskUndersample, key: tuple) -> tuple:
        root, pass_index, sample = key
        inputs, targets = [], []
        for j in indices:
            with draws.draw_scope(f"{sample}.{j}", pass_index=pass_index, seed=root):
                item = stage(self.base[j])
            inputs.append(item["task_input"].data)
            targets.append(item["task_target"].data)
        return torch.stack(inputs), torch.stack(targets)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(f"task {index} out of range for {len(self)} tasks per epoch")
        acceleration, support, query = self._draw()
        stage, key = self._stage(acceleration), draws.stage_key()
        out = {}
        for name, indices in (("support", support), ("query", query)):
            out[f"{name}_input"], out[f"{name}_target"] = self._fetch(indices, stage, key)
        if acceleration is not None:
            out["acceleration"] = torch.tensor(acceleration, dtype=torch.float64)
        return out

    def provenance(self) -> dict[str, Any]:
        """The options as read and what the mask stage applies, for ``split_provenance.plane``."""
        return {
            "options": dict(self.options),
            "stage": native.plane_meta_task_constants(),
            "draw": f"{DRAW_OPERATION}: (run seed, loader role, task index, pass index)",
            "pass_index_in_key": True,
            "flat_keys": ["support_input", "support_target", "query_input", "query_target"],
        }


def refuse_queue(route: str) -> None:
    """A task is whole base items; the patch queue serves patches."""
    if route == "queue":
        raise PlaneRefused(
            "wrapper",
            "meta_learning",
            None,
            "the plane serves meta tasks on whole items, not a queue",
        )
