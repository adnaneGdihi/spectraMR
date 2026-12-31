"""The training set of the second item kind of ``data.scanner_twin.item_mix``: items of the training
patients whose cell and patient are drawn per (epoch, index), outside the condition controller's
schedule. All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.data.plane.datasets.scanner_twin import _ScannerTwinDataset
from spectramr.data.rep_mask_patterns import seeded_generator

__all__ = ["ScannerTwinDrawnDataset"]

#: The item index range these items are drawn from; the split sets and the coils hold 0..3.
_ITEMS = 4 << 32


class ScannerTwinDrawnDataset(_ScannerTwinDataset):
    """``epoch_items`` scans, a pure function of the run's ``SeedPlan`` and (epoch, index)."""

    def __init__(self, config: Any, scanner: Any, plan: Any) -> None:
        super().__init__(config, scanner, plan, "train")
        self._epoch = torch.zeros((1,), dtype=torch.int64).share_memory_()

    def set_pass(self, number: int) -> None:
        """Called by the mixed loader, which counts this side's passes."""
        self._epoch.fill_(int(number))

    def __len__(self) -> int:
        return self.config.epoch_items

    def split_records(self) -> list[dict[str, Any]]:
        return self._records(self.config.train_patients)

    def item_seed(self, epoch: int, index: int) -> int:
        return self.plan.stream_bits(
            SeedStream.SCANNER_TWIN_CONDITION, epoch, _ITEMS + index, bits=62
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        epoch = int(self._epoch[0])
        gen = seeded_generator("scanner_twin_mix_cell", self.item_seed(epoch, index))
        cell = int(torch.randint(len(self.cells), (1,), generator=gen))
        patient = int(torch.randint(self.config.train_patients, (1,), generator=gen))
        return self._scan(cell, patient, epoch, index)
