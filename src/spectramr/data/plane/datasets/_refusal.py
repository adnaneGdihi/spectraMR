"""The refusal a plane dataset shell raises for a store miss only Python sees; Rust owns the text."""

from __future__ import annotations

from spectramr.data.plane._native import native


def planned(cls: str, owner: str, what: str) -> NotImplementedError:
    """``what`` of plane ``cls`` is not ported; ``owner`` names the deleted module that had it."""
    return NotImplementedError(native.DatasetIndex.not_ported_text(cls, owner, what))
