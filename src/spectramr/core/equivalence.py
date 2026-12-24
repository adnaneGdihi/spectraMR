"""How an alternative implementation compares with the reference one; the one vocabulary."""

from __future__ import annotations

from typing import Literal

Equivalence = Literal["reference", "bitwise", "allclose", "distribution-only", "differs"]

__all__ = ["Equivalence"]
