"""The ``synthetic`` and ``pde_synthetic`` routes on the plane: both splits from the same split
derivation the owner creators call (``synthetic_split``, ``pde_split``), served by the Rust
generators (``SyntheticDataset``, ``make_pde_dataset``).

The owner materialises every subject into a ``RecordedSubjectsDataset`` at construction; here an
item is generated when it is read, and the transform and split records are the owner's.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._generated_meta import GeneratedMeta
from spectramr.data.plane.datasets.darcy import make_pde_dataset
from spectramr.data.plane.datasets.synthetic import SyntheticDataset
from spectramr.data.plane.subject import Subject


class PdeSplitDataset(GeneratedMeta, torch.utils.data.Dataset):
    """One PDE split (``pde_split``'s dict) with the owner's transform and records."""

    _plane_transform_last = True

    def __init__(
        self, split: dict[str, Any], transform: Callable[[Subject], Subject] | None = None
    ) -> None:
        from spectramr.data.index.pde_seed import pde_sample_seed

        self.split = dict(split)
        self.transform = transform
        self._index = make_pde_dataset(**self.split)
        self._core = self._index._core
        problem, name, run_seed = split["problem"], split["split"], split["run_seed"]
        self._records = [
            {
                "synthetic_seed": pde_sample_seed(run_seed, problem, name, i),
                "file_id": f"{problem}_{name}_{i}",
            }
            for i in range(split["n_samples"])
        ]
        n = int(split["resolution"])
        hwd = (n, n, 1) if problem == "darcy_2d" else (n, 1, 1)
        self._set_generated_meta([r["file_id"] for r in self._records], hwd)

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._index.digest

    def split_records(self) -> list[dict[str, Any]]:
        """The owner's records: each item's seed (SPEC-LIFECYCLE-001 I10)."""
        return [dict(r) for r in self._records]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Subject:
        subject = self._index[idx]
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return subject


def synthetic_datasets(config: Any, train_tfm: Any, val_tfm: Any) -> tuple[Any, Any]:
    """``(train, val)`` of the ``synthetic`` route over the owner's draw indices."""
    from spectramr.data.plane_spec.synthetic_options import synthetic_split

    split = synthetic_split(config)
    return (
        SyntheticDataset(split["train"], split["patch"], transform=train_tfm),
        SyntheticDataset(split["val"], split["patch"], transform=val_tfm),
    )


def pde_datasets(config: Any, run_seed: int, train_tfm: Any, val_tfm: Any) -> tuple[Any, Any]:
    """``(train, val)`` of the ``pde_synthetic`` route; ``run_seed`` is the owner's root."""
    from spectramr.data.plane_spec.family_options import pde_split

    train, val = (pde_split(config, validation=v, run_seed=run_seed) for v in (False, True))
    return PdeSplitDataset(train, train_tfm), PdeSplitDataset(val, val_tfm)


__all__ = ["PdeSplitDataset", "pde_datasets", "synthetic_datasets"]
