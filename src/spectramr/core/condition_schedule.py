"""The condition schedule a dataset reads and a condition controller writes.

A *cell* is (patient class, protocol, scanner preset); its position in ``dataset.cells`` is the
``condition_index`` of a batch. The book holds the current epoch's items in shared memory, so
DataLoader worker processes, persistent ones included, see the schedule their parent published.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["Cell", "ScheduleBook", "ScheduledItem"]


@dataclass(frozen=True)
class Cell:
    patient_class: str
    anatomy: str
    protocol: str
    preset: str

    @property
    def name(self) -> str:
        return f"{self.patient_class}|{self.protocol}|{self.preset}"


@dataclass(frozen=True)
class ScheduledItem:
    epoch: int
    cell: int
    patient: int


class ScheduleBook:
    """``planner(epoch)`` returns ``(n_items, 2)`` int64 rows of (cell, patient index)."""

    def __init__(self, n_items: int, planner: Callable[[int], torch.Tensor]) -> None:
        self._table = torch.zeros((n_items, 2), dtype=torch.int64).share_memory_()
        self._epoch = torch.full((1,), -1, dtype=torch.int64).share_memory_()
        self._planner: Callable[[int], torch.Tensor] | None = planner

    def __getstate__(self) -> dict[str, Any]:
        # A worker only reads the published table; the planner stays in the parent.
        return {**self.__dict__, "_planner": None}

    def open_epoch(self, epoch: int) -> None:
        if self._planner is None:
            raise RuntimeError("only the process that built the ScheduleBook can open an epoch")
        self._table.copy_(self._planner(int(epoch)))
        self._epoch.fill_(int(epoch))

    def item(self, index: int) -> ScheduledItem:
        epoch = int(self._epoch[0])
        if epoch < 0:
            raise RuntimeError("no epoch is open: call set_epoch before reading a scheduled item")
        cell, patient = self._table[index].tolist()
        return ScheduledItem(epoch, cell, patient)
