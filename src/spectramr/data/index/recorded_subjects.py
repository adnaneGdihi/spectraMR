"""A subjects dataset wrapped to name the records it serves, for the split guard.

The owner-class synthetic, PDE and image-folder routes build bare subjects datasets, which cannot
carry ``split_records()`` (SPEC-LIFECYCLE-001 I10). Their creators wrap the dataset here with one
record per subject: a generator's records declare ``synthetic_seed`` (the identity source
``synthetic``, never inferred), a file-backed route's records name the file. The plane serves
these routes with its own record-bearing datasets, so the wrapper holds its dataset instead of
subclassing a namespace's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from torch.utils.data import Dataset


class RecordedSubjectsDataset(Dataset):
    """A subjects dataset plus ``split_records()``: one record per subject, same order."""

    def __init__(self, dataset: Any, records: Sequence[Mapping[str, Any]]) -> None:
        if len(records) != len(dataset):
            raise ValueError(
                f"{len(records)} split records for {len(dataset)} subjects: each subject "
                "needs exactly one record naming what it is."
            )
        self.dataset = dataset
        self._split_records = [dict(record) for record in records]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        return self.dataset[index]

    def __getattr__(self, name: str) -> Any:
        # Without this guard, unpickling recurses before __init__ has set ``dataset``.
        if name in ("dataset", "_split_records"):
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def served_items(self, order: list[int]) -> tuple[Any, list[int]]:
        return self.dataset, order

    def split_records(self) -> list[dict[str, Any]]:
        """The record of every subject, in serving order."""
        return [dict(record) for record in self._split_records]


def synthetic_records(seeds: Sequence[int], prefix: str) -> list[dict[str, Any]]:
    """Generator records: the seed is the identity; ``file_id`` keeps the digest deterministic."""
    return [{"synthetic_seed": int(seed), "file_id": f"{prefix}_seed{int(seed)}"} for seed in seeds]


def subject_file_records(subjects: Sequence[Any]) -> list[dict[str, Any]]:
    """A file-backed subject's record: its input's path (``sub-*`` labels survive), else its ``file_id``."""
    records = []
    for subject in subjects:
        path = getattr(subject.get("input"), "path", None)
        records.append(
            {"path": str(path), "file_id": subject.get("file_id")}
            if path is not None
            else {"file_id": subject.get("file_id")}
        )
    return records


__all__ = ["RecordedSubjectsDataset", "subject_file_records", "synthetic_records"]
