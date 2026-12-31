"""The schedule book: published items reach persistent DataLoader worker processes."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.condition_schedule import Cell, ScheduleBook


def _planner(epoch: int) -> torch.Tensor:
    return torch.stack([torch.arange(4) % 3, torch.arange(4) + 10 * epoch], dim=1)


class _Items(torch.utils.data.Dataset):
    def __init__(self, book: ScheduleBook) -> None:
        self.book = book

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> torch.Tensor:
        item = self.book.item(index)
        return torch.tensor([item.epoch, item.cell, item.patient])


@pytest.mark.parametrize("workers", [0, 2])
def test_every_epoch_reaches_the_workers(workers) -> None:
    book = ScheduleBook(4, _planner)
    loader = torch.utils.data.DataLoader(
        _Items(book), batch_size=2, num_workers=workers, persistent_workers=workers > 0
    )
    for epoch in range(3):
        book.open_epoch(epoch)
        rows = torch.cat(list(loader))
        assert rows.tolist() == [[epoch, i % 3, i + 10 * epoch] for i in range(4)]


def test_reading_before_an_epoch_is_open_raises() -> None:
    with pytest.raises(RuntimeError, match="no epoch is open"):
        ScheduleBook(4, _planner).item(0)


def test_cell_name_names_all_three_parts() -> None:
    assert Cell("brain/stroke/acute", "brain", "dwi_b0", "nominal").name == (
        "brain/stroke/acute|dwi_b0|nominal"
    )
