"""``CollateStrategyFactory.create`` over the plane strategies; the name check is Rust's
(``collate::Strategy::parse``, the owner's message).
Equivalence: the owner's names and message. Peak memory: none.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.plane._native import native
from spectramr.data.plane.collation.default import FlowCollateStrategy, RobustCollateStrategy
from spectramr.data.plane.collation.graph import GraphCollateStrategy
from spectramr.data.plane.collation.image import ImageCollateStrategy, SlabCollateStrategy
from spectramr.data.plane.collation.physics import PhysicsCollateStrategy
from spectramr.data.plane.collation.sequence import SequenceCollateStrategy

STRATEGIES = {
    "image": ImageCollateStrategy,
    "graph": GraphCollateStrategy,
    "sequence": SequenceCollateStrategy,
    "robust": RobustCollateStrategy,
    "physics": PhysicsCollateStrategy,
    "slab": SlabCollateStrategy,
    "flow": FlowCollateStrategy,
}


def create(data_type: str, **kwargs: Any) -> Any:
    """The strategy named ``data_type`` built with ``kwargs``; an unknown name raises."""
    return STRATEGIES[native.collate_strategy(data_type)](**kwargs)


__all__ = ["STRATEGIES", "create"]
