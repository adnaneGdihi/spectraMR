"""The datasets of ``dataset_type: scanner_twin``: a scheduled training set and two fixed sets
(probe, held-out) of patients no other set holds. Every item is SIMULATED.

An item is a pure function of the run's ``SeedPlan``, its cell and patient, and (epoch, index);
the probe and held-out sets use epoch 0 in their own index ranges, so they never change.
"""

from __future__ import annotations

import hashlib
import json
import logging
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.condition_schedule import Cell, ScheduleBook
from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.core.native_extension import extension_submodule
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets import _scanner_twin_every_kind  # noqa: F401
from spectramr.data.plane.datasets._measured_patients import MEASURED_CLASSES
from spectramr.data.plane.datasets._scanner_twin_contrasts import load_linalg, use_device
from spectramr.data.plane.datasets._scanner_twin_geometry import geometry_facts
from spectramr.data.plane.datasets._scanner_twin_ids import (
    first_volunteers,
    item_seeds_of,
    patient_of,
    patient_seed_of,
    subject_of,
    volunteer_of,
)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_record import (
    draw_facts,
    evaluation_scans,
    optional_facts,
)
from spectramr.data.plane.datasets._scanner_twin_timing import played

logger = logging.getLogger(__name__)

__all__ = [
    "ScannerTwinFixedDataset",
    "ScannerTwinTrainDataset",
    "patient_of",
    "patient_seed_of",
    "twin_cells",
    "volunteer_of",
]

#: The split each patient set draws its patients under, and the item index range it scans in.
SPLITS = {"train": 0, "probe": 1 << 32, "heldout": 2 << 32}


def twin_cells(config: Any, scanner: TwinScanner) -> tuple[Cell, ...]:
    """(patient class, protocol, preset); the position is ``condition_index``.

    An item kind that holds every protocol has one cell, whose protocol name is the kind's.
    """
    per_protocol = ITEM_KINDS[config.item].per_protocol
    return tuple(
        Cell(name, row[0], protocol, preset)
        for preset in config.scanners
        for name, row in scanner.classes.items()
        for protocol in (config.protocol_of[row[0]] if per_protocol else (config.item,))
    )


class _ScannerTwinDataset(torch.utils.data.Dataset):
    def __init__(self, config: Any, scanner: TwinScanner, plan: SeedPlan, split: str) -> None:
        self.config, self.scanner, self.plan, self.split = config, scanner, plan, split
        self.cells = twin_cells(config, scanner)

    def patient_seed(self, patient_class: str, index: int) -> int:
        return patient_seed_of(self.plan, self.split, patient_class, index)

    def volunteer(self, patient_class: str, index: int) -> str | None:
        """The person behind patient ``index`` of a measured class; each belongs to one set."""
        return volunteer_of(self.scanner, self.plan, self.split, patient_class, index)

    def _identity(self, patient_class: str, index: int) -> dict[str, Any]:
        """A measured or scanned patient is the volunteer, whatever is grown in them."""
        seed, person = self.patient_seed(patient_class, index), self.volunteer(patient_class, index)
        if person is None:
            return {"synthetic_seed": seed}
        if patient_class not in MEASURED_CLASSES:
            return {"subject_id": person}
        return self.scanner.measured.identity(person, seed)

    def item_seed(self, epoch: int, index: int) -> int:
        return self.plan.stream_bits(
            SeedStream.SCANNER_TWIN_CONDITION, epoch, SPLITS[self.split] + index, bits=62
        )

    def _records(self, patients: int) -> list[dict[str, Any]]:
        return [
            {
                **self._identity(name, i),
                "file_id": f"{self._subject(name, i)}-{self.patient_seed(name, i)}",
            }
            for name in self.scanner.classes
            for i in range(patients)
        ]

    def _subject(self, patient_class: str, index: int) -> str:
        return subject_of(self.split, patient_class, index)

    def _scan(self, cell_index: int, patient: int, epoch: int, index: int) -> dict[str, Any]:
        use_device(self.scanner.device)
        cell = self.cells[cell_index]
        item = self.scanner.build(
            cell.protocol,
            patient_class=cell.patient_class,
            preset=cell.preset,
            volunteer=self.volunteer(cell.patient_class, patient),
            **item_seeds_of(self, cell, patient, self.item_seed(epoch, index)),
        )
        subject = self._subject(cell.patient_class, patient)
        item["condition_index"] = torch.tensor(cell_index, dtype=torch.int64)
        item["subject_id"] = subject
        item["file_id"] = f"{subject}-{cell.protocol}"
        return item

    def bind_device(self, device: Any) -> None:
        """Simulate on the run's ``device`` from here on: CPU or CUDA, never one for the other."""
        device = torch.device("cpu" if device is None else device)
        if device.type == CudaBackend.device_type:
            gpu = extension_submodule(
                "data.dataset_type: scanner_twin on CUDA", "gpu", ("available",)
            )
            if not gpu.available():
                raise ValueError(
                    f"data.dataset_type: scanner_twin cannot simulate on {device}: spectramr_io "
                    "was built without CUDA or sees no device. Nothing runs on the host instead."
                )
        elif device.type != "cpu":
            raise ValueError(
                f"data.dataset_type: scanner_twin simulates on CPU or CUDA; the run resolved {device}."
            )
        load_linalg(device)  # before the loader has threads
        self.scanner.device = device


class ScannerTwinTrainDataset(_ScannerTwinDataset):
    """``epoch_items`` scans; which cell and patient each one is comes from the bound schedule."""

    def __init__(
        self, config: Any, scanner: TwinScanner, plan: SeedPlan, evaluation: dict[str, Any]
    ) -> None:
        super().__init__(config, scanner, plan, "train")
        self.train_patients = config.train_patients
        self.evaluation = evaluation
        self.evaluation_digest = evaluation["digest"]
        #: Of the held-out scanners, numbered after ``cells``: reported, never trained on.
        self.heldout_cells = evaluation["heldout_cells"]
        self.book: ScheduleBook | None = None

    def bind_schedule(self, book: ScheduleBook) -> None:
        self.book = book

    def set_epoch(self, epoch: int) -> None:
        if self.book is None:
            raise RuntimeError("scanner_twin training needs a condition_controller block")
        self.book.open_epoch(epoch)

    def __len__(self) -> int:
        return self.config.epoch_items

    def split_records(self) -> list[dict[str, Any]]:
        return self._records(self.train_patients)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.book is None:
            raise RuntimeError("scanner_twin training needs a condition_controller block")
        scheduled = self.book.item(index)
        return self._scan(scheduled.cell, scheduled.patient, scheduled.epoch, index)

    def bind_device(self, device: Any) -> None:
        super().bind_device(device)
        self.measure_visibility()

    def measure_visibility(self) -> None:
        """Fill ``evaluation["lesion_cnr"]``, once, on the bound device: the director binds one before
        the first step or score, which is where a session that hides its lesion is refused."""
        if (measure := self.evaluation.pop("measure_visibility", None)) is not None:
            self.evaluation["lesion_cnr"] = measure()

    def write_provenance(self, run_dir: Path) -> None:
        """The played ``.seq`` files and what they compute, once per run, under ``scanner_twin/``."""
        self.measure_visibility()
        out = Path(run_dir) / "scanner_twin"
        out.mkdir(parents=True, exist_ok=True)
        protocols: dict[str, Any] = {}
        for (anatomy, name), (text, seq) in sorted(self.evaluation["sequences"].items()):
            (out / f"{anatomy}_{name}.seq").write_text(text)
            slice_mm = self.evaluation["slice_mm"][anatomy]
            timing = played(self.scanner, anatomy, name, slice_mm, seq)
            protocols[f"{anatomy}/{name}"] = {"md5": seq.md5, **timing}
            if report := self.evaluation["limits"][anatomy, name]:
                protocols[f"{anatomy}/{name}"]["limits"] = report
        kept: dict[str, list[int]] = {}
        for split, rows in self.evaluation["lines"].items():
            for (anatomy, index, plays), (view, _) in zip(
                rows, self.evaluation["views"][split], strict=True
            ):
                slice_mm = self.evaluation["slice_mm"][anatomy]
                for protocol, _, lines in plays:
                    name = f"{split}_{index:04d}" + (f"_{protocol}" if len(plays) > 1 else "")
                    if not self.scanner.samples_lines(protocol):
                        kept[name] = lines
                        continue
                    text, _ = view.sequence(anatomy, protocol, slice_mm, lines)
                    (out / f"{name}.seq").write_text(text)
        if kept:
            # The whole sequence is played and these lines (or readouts) of it are served.
            (out / "kept_lines.json").write_text(json.dumps(kept))
        record = {
            "simulated": True,
            "scanners": {k: stated(v) for k, v in self.config.scanners.items()},
            "physiology": (body := self.config.physiology) and body.model_dump(mode="json"),
            "susceptibility": self.config.susceptibility,
            "blood_outflow": self.config.blood_outflow,
            "blood_flow": (flow := self.config.blood_flow) and stated(flow),
            "susceptibility_dephasing": self.config.susceptibility_dephasing,
            "device": str(self.scanner.device),
            "spectramr_io": version("spectramr-io"),
            "spectramr_io_build": self.evaluation["spectramr_io_build"],
            "protocols": protocols,
            "lesion_cnr": self.evaluation["lesion_cnr"],
            "evaluation_digest": self.evaluation_digest,
            "set_digests": self.evaluation["set_digests"],
            "input_scale": self.evaluation["input_scale"],
        }
        record |= optional_facts(self.config, self.scanner, first_volunteers(self))
        record |= geometry_facts(self.scanner, self.evaluation["slice_mm"])
        record |= draw_facts(self.config, self.evaluation["views"])
        if away := self.evaluation["heldout_scanners"]:
            record["heldout_scanners"] = {k: stated(v) for k, v in away.items()}
        (out / "provenance.json").write_text(json.dumps(record, indent=2, sort_keys=True))
        logger.info("[scanner_twin] SIMULATED data; protocols %s", protocols)


class ScannerTwinFixedDataset(_ScannerTwinDataset):
    """Each cell scanned once per patient of the set; items are simulated once and kept. The cells
    from ``first_cells`` on (held-out scanners) come after all the others, which so keep their items."""

    def __init__(
        self, config: Any, scanner: TwinScanner, plan: SeedPlan, split: str, patients: int,
        first_cells: int | None = None,
    ) -> None:  # fmt: skip
        super().__init__(config, scanner, plan, split)
        self.patients = patients
        self.first_cells = len(self.cells) if first_cells is None else first_cells
        groups = (range(self.first_cells), range(self.first_cells, len(self.cells)))
        self.rows = [(c, p) for group in groups for p in range(patients) for c in group]
        self._cache: dict[int, dict[str, Any]] = {}

    def bind_device(self, device: Any) -> None:
        super().bind_device(device)
        self._cache.clear()

    def __len__(self) -> int:
        return len(self.rows)

    def split_records(self) -> list[dict[str, Any]]:
        return self._records(self.patients)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index not in self._cache:
            cell, patient = self.rows[index]
            item = self._scan(cell, patient, 0, index)
            if cell >= self.first_cells:  # one patient, several scanners: say which in the rows
                item["file_id"] = f"{item['file_id']}-{self.cells[cell].preset}"
            self._cache[index] = item
        return dict(self._cache[index])

    def digest_part(self) -> tuple[str, list[tuple[str, int, list[Any]]], list[tuple[Any, dict]]]:
        """blake2b-256 of what the set scans, the scans of each item with their lines, and the
        view of the scanner and the drawn values of each item."""
        lines, views = evaluation_scans(self)
        state = [
            (
                self.cells[c].name,
                self.patient_seed(self.cells[c].patient_class, p),
                self.item_seed(0, i),
            )
            for i, (c, p) in enumerate(self.rows)
        ]
        digest = hashlib.blake2b(json.dumps(state).encode(), digest_size=32).hexdigest()
        return digest, lines, views
