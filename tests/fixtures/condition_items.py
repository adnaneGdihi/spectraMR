"""A small ``condition_items`` dataset route that reads a condition schedule, and a tiny run on it.

It stands in for the scanner twin: every item is a function of (epoch, item, cell, patient), and
cells differ in noise level so their probe scores differ.
"""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from spectramr.config.settings import TrainingSettings
from spectramr.core.condition_schedule import Cell, ScheduleBook
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.builders.dataset_routes import DATASET_REGISTRY, register_dataset
from spectramr.data.plane_spec.split_families import SPLIT_FAMILIES
from spectramr.data.plane_spec.synthetic_options import synthetic_options
from tests.fixtures.tiny_cpu_run import tiny_config

ROUTE = "condition_items"
CELLS = tuple(
    Cell(f"{anatomy}/healthy", anatomy, protocol, "nominal")
    for anatomy in ("brain", "knee")
    for protocol in ("t1w", "t2w")
)
EPOCH_ITEMS = 6
TRAIN_PATIENTS = 5


def make_item(cell: int, patient: int, epoch: int, item: int) -> dict[str, torch.Tensor]:
    target = torch.rand(1, 16, 16, generator=torch.Generator().manual_seed(1000 * cell + patient))
    noise = torch.randn(1, 16, 16, generator=torch.Generator().manual_seed(100 * epoch + item))
    return {
        "input": target + 0.05 * (cell + 1) * noise,
        "target": target,
        "condition_index": torch.tensor(cell, dtype=torch.int64),
        "patient": torch.tensor(patient, dtype=torch.int64),
        "epoch": torch.tensor(epoch, dtype=torch.int64),
    }


class ScheduledItems(torch.utils.data.Dataset):
    """Training items: what each one is comes from the book its controller binds."""

    cells = CELLS
    train_patients = TRAIN_PATIENTS
    evaluation_digest = "digest-of-the-probe-set"

    def __init__(self, n_items: int = EPOCH_ITEMS) -> None:
        self.n_items = n_items
        self.book: ScheduleBook | None = None

    def bind_schedule(self, book: ScheduleBook) -> None:
        self.book = book

    def set_epoch(self, epoch: int) -> None:
        assert self.book is not None
        self.book.open_epoch(epoch)

    def __len__(self) -> int:
        return self.n_items

    def split_records(self) -> list[dict[str, Any]]:
        return [{"synthetic_seed": p, "file_id": f"train-{p}"} for p in range(TRAIN_PATIENTS)]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        assert self.book is not None
        scheduled = self.book.item(index)
        return make_item(scheduled.cell, scheduled.patient, scheduled.epoch, index)


class ProbeItems(torch.utils.data.Dataset):
    """Two fixed patients per cell, outside the training patients."""

    def __len__(self) -> int:
        return 2 * len(CELLS)

    def split_records(self) -> list[dict[str, Any]]:
        return [{"synthetic_seed": p, "file_id": f"probe-{p}"} for p in (100, 101)]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return make_item(index % len(CELLS), 100 + index // len(CELLS), 0, index)


def condition_item_datasets(config: Any, train_tfm: Any, val_tfm: Any) -> tuple[Any, Any]:
    del config, train_tfm, val_tfm
    return ScheduledItems(), ProbeItems()


def _plane_split(data: Any, *, validation: bool, precision: Any) -> tuple[str, Any]:
    del data, validation
    return "synthetic", synthetic_options((16, 16, 1), precision)


@contextmanager
def condition_route() -> Generator[None]:
    """The route while a run needs it: a registered name outlives the test in one process."""
    seamed = DatasetInstantiator._CLASS_SEAMED_ROUTES
    register_dataset(ROUTE, condition_item_datasets, indexed=False, plain_loader=True)
    # The plane names an item of every route; this one borrows the ``synthetic`` kind.
    SPLIT_FAMILIES[ROUTE] = _plane_split
    DatasetInstantiator._CLASS_SEAMED_ROUTES = seamed | {ROUTE}
    try:
        yield
    finally:
        DATASET_REGISTRY.pop(ROUTE)
        SPLIT_FAMILIES.pop(ROUTE)
        DatasetInstantiator._CLASS_SEAMED_ROUTES = seamed


def condition_config(
    out: Path, *, controller: str, iterations: int, workers: int = 0, **knobs: Any
) -> Any:
    raw = tiny_config(out, iterations=iterations).model_dump(mode="python", exclude_unset=True)
    raw["data"] = {
        "dataset_type": ROUTE,
        "collation": {"strategy": "robust"},
        "loader": {"batch_size": 2, "num_workers": workers, "persistent_workers": workers > 0},
        "domain": {"target_channels": 1},
    }
    raw["validation"] = {
        "schedule": {"interval_steps": 3},
        "loader": {"batch_size": 2, "num_workers": 0},
    }
    raw["checkpoint"] = {"enabled": True, "save_interval": 6}
    raw["condition_controller"] = {"type": controller, "min_progress": 0.0, **knobs}
    return TrainingSettings.settings_from_dict(raw)


def run_condition(out: Path, *, resume: bool = False, **knobs: Any) -> dict[str, Any]:
    from spectramr.core.execution_ledger import ExecutionLedger
    from spectramr.pipelines import run_training_pipeline

    ExecutionLedger.begin_run()
    with condition_route():
        return run_training_pipeline(
            condition_config(out, **knobs), device="cpu", resume_path="auto" if resume else None
        )
