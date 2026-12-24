"""``pathology_recall``: the R4 pathology-recall certificate; declared, refused until a lesion detector exists."""

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.pathology_recall_op import (
    PathologyRecallOpConfig,
    PathologyRecallReport,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult


@register_checkpoint_op(
    "pathology_recall",
    stage=LifecycleStage.CALIBRATE,
    config=PathologyRecallOpConfig,
    report=PathologyRecallReport,
    loaders=("calibration",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves", "calibration_split_disjoint"),
)
class PathologyRecall:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Refuse by name: the certificate needs a lesion detector that is not implemented (#3041).

        SPEC-LIFECYCLE-001 U2. Raises before any weight is loaded or loader read.
        """
        classes = list(ctx.config.classes)  # type: ignore[attr-defined]
        raise NotImplementedError(
            "pathology_recall needs a lesion detector that turns reconstructions into "
            f"empirical_recall for {classes}; none is implemented, so the certificate is not "
            "computable (#3041)."
        )
