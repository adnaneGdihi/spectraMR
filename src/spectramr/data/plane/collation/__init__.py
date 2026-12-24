"""The collate strategies of ``data/collation/strategies.py`` on the Rust collate.

Each class takes its owner's constructor arguments and ``collate(batch)`` returns the owner's
batch; ``collate(batch, out=...)`` writes the named tensor keys into the caller's tensors (the
slot a pinned ring will supply) and ``layout(batch)`` gives their shapes and dtypes first. Not
wired: ``DataPipelineDirector`` still builds the owner's strategies.
Equivalence and peak memory: stated per module.
"""

from spectramr.data.plane.collation.default import (
    FlowCollateStrategy,
    RobustCollateStrategy,
    default_collate,
)
from spectramr.data.plane.collation.factory import STRATEGIES, create
from spectramr.data.plane.collation.graph import GraphCollateStrategy
from spectramr.data.plane.collation.image import ImageCollateStrategy, SlabCollateStrategy
from spectramr.data.plane.collation.mixed import MixedModalityCollateStrategy
from spectramr.data.plane.collation.physics import PhysicsCollateStrategy
from spectramr.data.plane.collation.precision_guard import (
    CHECKED_KEYS,
    PrecisionGuardedCollate,
    check_batch_precision,
    guard_collate,
)
from spectramr.data.plane.collation.sequence import SequenceCollateStrategy

__all__ = [
    "CHECKED_KEYS",
    "STRATEGIES",
    "FlowCollateStrategy",
    "GraphCollateStrategy",
    "ImageCollateStrategy",
    "MixedModalityCollateStrategy",
    "PhysicsCollateStrategy",
    "PrecisionGuardedCollate",
    "RobustCollateStrategy",
    "SequenceCollateStrategy",
    "SlabCollateStrategy",
    "check_batch_precision",
    "create",
    "default_collate",
    "guard_collate",
]
