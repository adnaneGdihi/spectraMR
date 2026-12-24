"""The patch-fit filter on the train index records, applied before any plane dataset exists.

A plane dataset's items are fixed at construction, so a subject smaller than the queue's patch
(F10/E35) is dropped from the records the dataset is built from, never from the dataset.
Records without a ``shape`` are left whole: the queue route reads their file headers and filters
them itself (``director_build._queue``).
"""

from __future__ import annotations

import logging
from typing import Any

from spectramr.data.plane_spec import queue_guards as guards

logger = logging.getLogger(__name__)

__all__ = ["narrow_to_patch_fit"]


def narrow_to_patch_fit(index: list[dict[str, Any]], queue_config: Any) -> list[dict[str, Any]]:
    """``index`` without the records smaller than the queue patch; ``index`` itself when none is.

    Raises ``ValueError`` (``require_a_subject_fits``) when no record fits.
    """
    if not index or not all(isinstance(r, dict) and r.get("shape") for r in index):
        return index
    fit = guards.patch_fit(queue_config.patch_size, queue_config.pads_smaller_slices)
    kept = [r for r in index if guards.record_fits(r, fit)]
    if len(kept) == len(index):
        return index
    logger.warning(
        "[QUEUE] F10/E35: dropped %d subject(s) with spatial extent < patch_size=%s (from the "
        "record shapes, no voxel load).",
        len(index) - len(kept),
        tuple(fit),
    )
    guards.require_a_subject_fits("train", len(index), kept, fit)
    return kept
