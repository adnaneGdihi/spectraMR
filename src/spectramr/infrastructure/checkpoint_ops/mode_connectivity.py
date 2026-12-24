"""``mode_connectivity``: the standalone barrier diagnostic between two sources (SPEC-LIFECYCLE-001 C4)."""

import torch

from spectramr.config.schemas.checkpoint_ops.consolidation import ModeConnectivitySchema
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops import consolidation_support as support
from spectramr.infrastructure.checkpoint_ops.consolidation_reports import BarrierReport
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult
from spectramr.infrastructure.optimization.mode_connectivity import BarrierRefusedError


@register_checkpoint_op(
    "mode_connectivity",
    stage=LifecycleStage.CONSOLIDATE,
    config=ModeConnectivitySchema,
    report=BarrierReport,
    loaders=("val",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class ModeConnectivity:
    max_sources = 2

    def run(self, ctx: OperationContext) -> OperationResult:
        """Barrier between ``sources[0]`` and ``sources[1]``; ``BarrierReport`` out, ``sources[0]`` kept.

        SPEC-LIFECYCLE-001 C4. Output adds ``ops["mode_connectivity"] = {alphas, curve}``; raises
        ``BarrierRefusedError`` above ``barrier.max_relative`` (the operation's only candidate).
        ``grid_points`` val passes, one host sync each.
        """
        cfg: ModeConnectivitySchema = ctx.config  # type: ignore[assignment]
        if len(ctx.sources) != 2:
            raise ValueError(
                f"mode_connectivity compares exactly two sources; got {len(ctx.sources)}"
            )
        (_, a), (_, b) = (support.released_snapshot(ctx, i) for i in (0, 1))
        grid = cfg.barrier.grid_points
        result = support.barrier_between(
            ctx, a, b, metric=cfg.selection.metric, grid=grid, num_batches=cfg.barrier.num_batches
        )
        threshold = cfg.barrier.max_relative
        if support.exceeds(result, cfg):
            raise BarrierRefusedError(
                f"mode_connectivity: relative barrier {result.relative:.4g} exceeds max_relative={threshold}; "
                f"curve {list(result.curve)}"
            )
        ops = {
            **ctx.sources[0].get("ops", {}),
            "mode_connectivity": {
                "alphas": torch.linspace(0.0, 1.0, grid),
                "curve": torch.tensor(result.curve),
            },
        }
        report = BarrierReport(
            barrier=result.barrier, relative=result.relative, curve=result.curve,
            threshold=threshold, refused=False,
        )  # fmt: skip
        return OperationResult(state={**ctx.sources[0], "ops": ops}, report=report)  # type: ignore[arg-type]
