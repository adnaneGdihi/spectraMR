"""``ema_select``: release the raw generator or its EMA shadow, whichever scores better (SPEC-LIFECYCLE-001 C1)."""

import math

from pydantic import BaseModel, ConfigDict

from spectramr.config.schemas.checkpoint_ops.consolidation import EmaSelectSchema, SelectionSchema
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.metrics.metric_directions import metric_higher_is_better
from spectramr.infrastructure.checkpoint_ops.consolidation_support import (
    require_forward,
    score_candidate,
)
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.stage_digest import state_checksum
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult
from spectramr.infrastructure.checkpointing.restore import CheckpointPartMissingError


class ShadowNeverUpdatedError(ValueError):
    """``generator`` and ``ema`` hold byte-identical weights: the shadow never moved."""


class EmaSelectReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    mode: str
    scores: dict[str, float]  # {"generator", "ema"}
    winner: str
    weight_checksums: dict[str, str]


def _score(ctx: OperationContext, part: str, metric_name: str, limit: int | None) -> float:
    """Mean of ``metric`` over ``val`` with ``part`` loaded, through the one scorer and the arm's forward."""
    ctx.load_weights(0, part)
    mean = score_candidate(
        ctx.model,
        ctx.loaders["val"],
        forward=require_forward(ctx),
        metric=metric_name,
        device=ctx.device,
        num_batches=limit,
    )
    if math.isnan(mean):
        raise ValueError(f"ema_select: {metric_name} of the {part!r} part is NaN")
    return mean


@register_checkpoint_op(
    "ema_select",
    stage=LifecycleStage.CONSOLIDATE,
    config=EmaSelectSchema,
    report=EmaSelectReport,
    loaders=("val",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class EmaSelect:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Score ``generator`` and ``ema`` on ``val``, stamp ``released_part`` and ``shadow_dtype``.

        SPEC-LIFECYCLE-001 C1. Raises without an ``ema`` part and ``ShadowNeverUpdatedError`` when both
        checksums are equal. Once per run: two passes over ``val``, no training-loop cost. A tie
        releases the raw generator, so the shadow must be strictly better to win.
        """
        source = ctx.sources[0]
        if not source.get("ema"):
            raise CheckpointPartMissingError(
                "ema_select needs a source with an 'ema' part; it holds none"
            )
        weights = {"generator": source["models"]["generator"], "ema": source["ema"]["generator"]}
        checksums = {part: state_checksum(sd) for part, sd in weights.items()}
        if checksums["generator"] == checksums["ema"]:
            raise ShadowNeverUpdatedError(
                f"generator and ema hold identical weights ({checksums['ema']}): the shadow never updated"
            )
        selection: SelectionSchema = ctx.config.selection
        higher = metric_higher_is_better(selection.metric)
        scores = {p: _score(ctx, p, selection.metric, selection.num_batches) for p in weights}
        ema_wins = (
            scores["ema"] > scores["generator"] if higher else scores["ema"] < scores["generator"]
        )
        winner = "ema" if ema_wins else "generator"
        dtype = next(str(t.dtype) for t in weights["ema"].values() if t.is_floating_point())
        manifest = source["meta"]["manifest"]
        lifecycle = {
            **manifest.get("lifecycle", {}),
            "released_part": winner,
            "shadow_dtype": dtype,
        }
        state = {
            **source,
            "meta": {**source["meta"], "manifest": {**manifest, "lifecycle": lifecycle}},
        }
        report = EmaSelectReport(
            metric=selection.metric,
            mode="max" if higher else "min",
            scores=scores,
            winner=winner,
            weight_checksums=checksums,
        )
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]


__all__ = [
    "EmaSelect",
    "EmaSelectReport",
    "EmaSelectSchema",
    "SelectionSchema",
    "ShadowNeverUpdatedError",
]
