"""The Python draw formula the frozen goldens were recorded with (production draws are io's).

A generator keyed on ``(run_seed, transform, file_id, slice_index, salt)`` in the SeedPlan's
``data_sample`` stream, never ``hash()``, which is salted per process.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import derive_seed


def per_sample_generator(
    subject: Any, transform: str, *, run_seed: int | None = None, salt: object = None
) -> torch.Generator:
    """A CPU generator for one sample (``run_seed`` None -> 0).

    Raises:
        ValueError: if the subject carries no ``file_id``.
    """
    file_id = subject.get("file_id")
    if file_id is None or file_id == "":
        raise ValueError(f"{transform}: this subject carries no `file_id`.")
    slice_index = subject.get("slice_index")
    if isinstance(slice_index, torch.Tensor):
        slice_index = slice_index.reshape(-1)[0]
    keys = (transform, str(file_id), None if slice_index is None else int(slice_index), salt)
    token = "|".join(str(k) for k in keys)
    seed = derive_seed(0 if run_seed is None else int(run_seed), SeedStream.DATA_SAMPLE, (token,))
    return torch.Generator().manual_seed(seed)
