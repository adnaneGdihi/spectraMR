"""What the queue route asks of a generated dataset without generating an item.

The patch filter (``queue_guards.filter_patch_compatible_subjects``) reads ``index`` records'
``shape`` when every record has one, else it generates every item; the queue's epoch length reads
``dry_iter``. A generated item's extent is fixed by its options, so both come from metadata.
"""

from __future__ import annotations

from typing import Any

import torch


class GeneratedMeta:
    """``index`` and ``dry_iter`` for a generated split whose items are all ``(H, W, D)``."""

    def _set_generated_meta(self, file_ids: list[str], hwd: tuple[int, int, int]) -> None:
        h, w, d = (int(n) for n in hwd)
        # ``record_hwd`` reads a non-NIfTI shape as slice-leading ``[D, C, H, W]``.
        self.index = [{"file_id": f, "shape": [d, 1, h, w]} for f in file_ids]

    def dry_iter(self) -> list[Any]:
        """Metadata-only shells for the queue's epoch length, as ``OracleBssfpDataset``'s."""
        from spectramr.data.plane.image import ScalarImage
        from spectramr.data.plane.subject import Subject

        stub = torch.zeros(1, 1, 1, 1)
        return [Subject(input=ScalarImage(tensor=stub), file_id=r["file_id"]) for r in self.index]


__all__ = ["GeneratedMeta"]
