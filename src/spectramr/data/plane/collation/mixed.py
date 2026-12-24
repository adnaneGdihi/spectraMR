"""``MixedModalityCollateStrategy``: the owner's composition over plane strategies.
Equivalence: bitwise, through its strategies. Peak memory: their batches.
"""

from __future__ import annotations

from typing import Any


class MixedModalityCollateStrategy:
    """``data/collation/strategies.py::MixedModalityCollateStrategy``: each named modality
    present in the first item is collated by its strategy as a one-key batch."""

    def __init__(self, strategies: dict[str, Any]) -> None:
        self.strategies = strategies

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Empty batch")
        return {
            name: strategy.collate([{name: item[name]} for item in batch])
            for name, strategy in self.strategies.items()
            if name in batch[0]
        }


__all__ = ["MixedModalityCollateStrategy"]
