"""Which slice each k-space row of a validation batch is, and the seeds keyed on it.

A seed keyed on a row's position repeats across batches and moves with
``validation.loader.batch_size``. The key here is the slice itself: the served file and
the slice's index in its volume, read off the batch. Depth folded into the batch axis is
subject-major (``align_scale_to_batch``), so row ``r`` of ``P`` subjects is slice
``r % (rows // P)`` of subject ``r // (rows // P)``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from spectramr.data.batch_types import read_batch_field

__all__ = ["require_slice_keys", "row_contrasts", "row_identities", "slice_seed"]


def _per_subject(batch: Any, name: str) -> list[Any] | None:
    value = read_batch_field(batch, name)
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.reshape(-1).tolist()
    return [value] if isinstance(value, str) else list(value)


def _expand(values: list[Any], rows: int, name: str) -> tuple[list[Any], int]:
    if not values or rows % len(values):
        raise ValueError(f"The batch's {len(values)} {name!r} entries cannot label {rows} rows.")
    depth = rows // len(values)
    return [values[r // depth] for r in range(rows)], depth


def row_identities(batch: Any, rows: int, batch_index: int | None) -> list[str]:
    """``"<file_id>:<slice>"`` per row; ``"#<global row>"`` when the batch names no file.

    The fallback ``batch_index * rows + r`` is stable only for a non-shuffled validation
    loader whose batches are full; it is used only when the dataset publishes no
    ``file_id``.

    Raises:
        ValueError: neither a ``file_id`` nor a batch index, or counts that do not divide.
    """
    files = _per_subject(batch, "file_id")
    if files is None:
        if batch_index is None:
            raise ValueError(
                "The validation batch carries no 'file_id' and no batch index was passed, so "
                "its slices have no stable identity to seed the reverse process with."
            )
        return [f"#{int(batch_index) * rows + r}" for r in range(rows)]
    names, depth = _expand([str(f) for f in files], rows, "file_id")
    starts = _per_subject(batch, "slice_index")
    first = (
        [0] * rows if starts is None else _expand([int(s) for s in starts], rows, "slice_index")[0]
    )
    return [f"{names[r]}:{first[r] + r % depth}" for r in range(rows)]


def row_contrasts(batch: Any, rows: int) -> list[str] | None:
    """The contrast name of each row, or ``None`` when the batch names none."""
    names = _per_subject(batch, "contrast")
    return None if names is None else _expand([str(n) for n in names], rows, "contrast")[0]


def slice_seed(base: int, acceleration: float, key: str) -> int:
    """A seed fixed by the arm's seed, the level and the slice, and by nothing else."""
    digest = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
    level = round(float(acceleration) * 1000)
    return int(np.random.SeedSequence([int(base), level, digest]).generate_state(1)[0])


def require_slice_keys(keys: Sequence[str] | None, rows: int, owner: str) -> list[str]:
    """``keys`` as a list of ``rows`` identities; raises rather than seed on positions."""
    if keys is None or len(keys) != rows:
        raise ValueError(
            f"{owner} seeds its reverse process per slice and needs one slice key per row "
            f"({rows}); got {None if keys is None else len(keys)}."
        )
    return list(keys)
