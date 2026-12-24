"""Two-registry stage resolver (SPEC-LIFECYCLE-001 X1/X3, lane A rev2 section 2)."""

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.enums import ConfigKind, LifecycleStage
from spectramr.infrastructure.checkpoint_ops.registry import get_checkpoint_op


def lifecycle_stage_of(
    kind: ConfigKind | str, raw: Mapping[str, Any]
) -> LifecycleStage | None:
    """The stage of a raw config: the strategy table for ``train``, the operation registry otherwise.

    SPEC-LIFECYCLE-001 X3. Host-side lookup, no model. An unknown ``kind`` or operation name raises.
    """
    kind = ConfigKind(kind)
    if kind is ConfigKind.TRAIN:
        from spectramr.infrastructure.training.lifecycle_stage import (
            lifecycle_stage_of as train_stage,
        )

        return train_stage(raw)
    return get_checkpoint_op(raw["operation"]).stage
