"""``SequenceCollateStrategy`` on ``native.collate_sequence``: bitwise the owner's tensors.
Equivalence: bitwise with the owner. Peak memory: the batch.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.plane._native import native


class SequenceCollateStrategy:
    """``data/collation/strategies.py::SequenceCollateStrategy``; options are checked here."""

    def __init__(
        self,
        padding_mode: str = "zeros",
        max_length: int | None = None,
        pad_token_id: int = 0,
        threads: int | None = None,
    ) -> None:
        self.options = {
            "padding_mode": padding_mode,
            "max_length": max_length,
            "pad_token_id": pad_token_id,
        }
        self.threads = threads
        native.collate_check_options("sequence", self.options)

    def collate(self, batch: list[Any], out: dict[str, Any] | None = None) -> dict[str, Any]:
        return native.collate_sequence(batch, self.options, out, self.threads)

    def layout(self, batch: list[Any]) -> dict[str, Any]:
        return native.collate_layout("sequence", batch, self.options)


__all__ = ["SequenceCollateStrategy"]
