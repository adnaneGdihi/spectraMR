"""``soup_uniform`` and ``soup_greedy``: model soups of several sources (SPEC-LIFECYCLE-001 C3, C4)."""

import itertools
import math

from spectramr.config.schemas.checkpoint_ops.consolidation import SoupSchema
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops import consolidation_support as support
from spectramr.infrastructure.checkpoint_ops.consolidation_reports import (
    AveragingReport,
    RefusedIngredient,
)
from spectramr.infrastructure.checkpoint_ops.consolidation_support import ForeignParentError
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult
from spectramr.infrastructure.optimization.mode_connectivity import (
    BarrierRefusedError,
    BarrierResult,
)
from spectramr.infrastructure.optimization.norm_statistics import recompute_norm_statistics
from spectramr.infrastructure.optimization.weight_averaging import WeightAverager, blend_states
from spectramr.models.blocks.kan_regrid import state_on_grids_of

__all__ = ["ForeignParentError", "NoIngredientAcceptedError", "SoupGreedy", "SoupUniform"]


class NoIngredientAcceptedError(ValueError):
    """Every ingredient was refused by the barrier or by the greedy rule."""


def _check_block(cfg: SoupSchema) -> None:
    # last_k and extra_checkpoints are in the schema but have no semantics yet (rule 8): refuse them.
    if cfg.last_k is not None or cfg.extra_checkpoints:
        raise ValueError(
            "soup: `last_k` and `extra_checkpoints` are not read by any soup yet; leave them unset"
        )


def _check_ancestry(ctx: OperationContext) -> None:
    roots = [support.ancestry(s) for s in ctx.sources]
    if any(r != roots[0] for r in roots):
        raise ForeignParentError(
            f"soup sources descend from different first-generation parents: {roots}"
        )


def _snapshots(ctx: OperationContext) -> tuple[list[str], list[dict]]:
    """Every source's released part and weights, each loaded and copied once."""
    pairs = [support.released_snapshot(ctx, i) for i in range(len(ctx.sources))]
    return [p for p, _ in pairs], [sd for _, sd in pairs]


def _names(ctx: OperationContext, parts: list[str]) -> tuple[str, ...]:
    paths = [str(p) for p in ctx.source_paths] or [f"source[{i}]" for i in range(len(ctx.sources))]
    return tuple(f"{p}:{part}" for p, part in zip(paths, parts, strict=True))


def _refuse(result: BarrierResult, cfg: SoupSchema, a: int, b: int) -> None:
    if support.exceeds(result, cfg):
        raise BarrierRefusedError(
            f"soup: relative barrier {result.relative:.4g} between sources {a} and {b} exceeds "
            f"max_relative={cfg.barrier.max_relative}"
        )


@register_checkpoint_op(
    "soup_uniform",
    stage=LifecycleStage.CONSOLIDATE,
    config=SoupSchema,
    report=AveragingReport,
    loaders=("train", "val"),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class SoupUniform:
    def run(self, ctx: OperationContext) -> OperationResult:
        """Uniform mean of every source's released part; ``AveragingReport`` out.

        SPEC-LIFECYCLE-001 C3. Raises ``ForeignParentError`` on a foreign parent fingerprint and
        ``BarrierRefusedError`` when any pairwise barrier exceeds the threshold. Reads
        ``loaders["val"]`` and ``loaders["train"]`` only; pairs cost ``grid_points`` val passes each.
        """
        cfg: SoupSchema = ctx.config  # type: ignore[assignment]
        _check_block(cfg)
        _check_ancestry(ctx)
        metric, worst = cfg.selection.metric, None
        parts, snaps = _snapshots(ctx)
        snaps = [state_on_grids_of(ctx.model, sd, snaps[0]) for sd in snaps]
        for a, b in itertools.combinations(range(len(ctx.sources)), 2):
            result = support.barrier_between(
                ctx, snaps[a], snaps[b],
                metric=metric, grid=cfg.barrier.grid_points, num_batches=cfg.barrier.num_batches,
            )  # fmt: skip
            _refuse(result, cfg, a, b)
            worst = result if worst is None or result.relative > worst.relative else worst
        averager = WeightAverager(ctx.model)
        for sd in snaps:
            averager.add(sd)
        state, report = support.averaged_output(
            ctx, averager.module.state_dict(), source_index=0, metric=metric,
            bn_batches=cfg.bn_recompute_batches, score_batches=cfg.selection.num_batches,
            ops=ctx.sources[0].get("ops", {}), ingredients=_names(ctx, parts), barrier=worst,
            accepted=tuple(range(len(ctx.sources))),
        )  # fmt: skip
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]


@register_checkpoint_op(
    "soup_greedy",
    stage=LifecycleStage.CONSOLIDATE,
    config=SoupSchema,
    report=AveragingReport,
    loaders=("train", "val"),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class SoupGreedy:
    def run(self, ctx: OperationContext) -> OperationResult:
        """Wortsman greedy soup, selection on ``loaders["val"]`` only (G14: ``test`` never read).

        SPEC-LIFECYCLE-001 C3. A barrier-refused ingredient is skipped and recorded with its curve;
        raises ``NoIngredientAcceptedError`` when none remains. Ingredients are tried best score
        first and kept when the soup is not worse; one host sync per candidate score.
        """
        cfg: SoupSchema = ctx.config  # type: ignore[assignment]
        _check_block(cfg)
        _check_ancestry(ctx)
        metric = cfg.selection.metric
        higher = support.mode_of(metric) == "max"

        def score(weights) -> float:
            ctx.model.load_state_dict(weights, strict=True)
            recompute_norm_statistics(
                ctx.model, ctx.loaders["train"], max_batches=cfg.bn_recompute_batches
            )
            return support.score_candidate(
                ctx.model, ctx.loaders["val"], forward=support.require_forward(ctx), metric=metric,
                device=ctx.device, num_batches=cfg.selection.num_batches,
            )  # fmt: skip

        parts, snaps = _snapshots(ctx)
        singles, refused = {}, []
        for i, sd in enumerate(snaps):
            value = score(sd)
            if math.isfinite(value):
                singles[i] = value
            else:
                refused.append(RefusedIngredient(source=i, reason=f"non-finite {metric} score"))
        if not singles:
            raise NoIngredientAcceptedError(f"no soup ingredient has a finite {metric} score")
        order = sorted(singles, key=singles.__getitem__, reverse=higher)
        soup = snaps[order[0]]
        best, accepted, worst = singles[order[0]], [order[0]], None
        for i in order[1:]:
            cand = state_on_grids_of(ctx.model, snaps[i], soup)
            result = support.barrier_between(
                ctx, soup, cand, metric=metric, grid=cfg.barrier.grid_points,
                num_batches=cfg.barrier.num_batches,
            )  # fmt: skip
            if support.exceeds(result, cfg):
                refused.append(RefusedIngredient(source=i, reason="barrier", curve=result.curve))
                continue
            trial = blend_states(soup, cand, 1.0 / (len(accepted) + 1))
            value = score(trial)
            if math.isfinite(value) and (value >= best if higher else value <= best):
                soup, best = trial, value
                accepted.append(i)
                worst = result if worst is None or result.relative > worst.relative else worst
            else:
                refused.append(RefusedIngredient(source=i, reason=f"{metric} did not hold"))
        state, report = support.averaged_output(
            ctx, soup, source_index=order[0], metric=metric, bn_batches=cfg.bn_recompute_batches,
            score_batches=cfg.selection.num_batches, ops=ctx.sources[order[0]].get("ops", {}),
            ingredients=_names(ctx, parts), barrier=worst, accepted=tuple(sorted(accepted)),
            refused=tuple(refused),
        )  # fmt: skip
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]
