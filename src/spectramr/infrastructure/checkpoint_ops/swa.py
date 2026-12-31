"""``swa``: the mean of a run's last ``last_k`` step files (SPEC-LIFECYCLE-001 C2)."""

from pathlib import Path

import torch

from spectramr.config.schemas.checkpoint_ops.consolidation import SwaSchema
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops import consolidation_support as support
from spectramr.infrastructure.checkpoint_ops.consolidation_reports import AveragingReport
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult
from spectramr.infrastructure.checkpointing.layout import (
    CheckpointLayout,
    parse,
    run_dir_of,
)
from spectramr.infrastructure.optimization.mode_connectivity import BarrierRefusedError
from spectramr.infrastructure.optimization.weight_averaging import WeightAverager
from spectramr.models.blocks.kan_regrid import state_on_grids_of


class InsufficientStepFilesError(ValueError):
    """The parent run retains fewer than ``swa.last_k`` step files."""


class AmbiguousStepFileError(ValueError):
    """One step is held in two formats; which one is meant is undecided."""


def swa_ingredient_paths(run_dir: str | Path, last_k: int) -> list[Path]:
    """The ``last_k`` newest step files of ``run_dir``, oldest first, ordered by step number.

    ``CheckpointLayout.entries()`` sorts by file name, so this sorts by ``CheckpointName.step``
    and keeps ``role == "step"`` only; one step in two formats is an error. Raises
    ``InsufficientStepFilesError("swa.last_k=K but parent retains only N step files: [steps]")``.

    SPEC-LIFECYCLE-001 C2. Host-side directory listing, once per run.
    """
    found = [n for n in CheckpointLayout.for_run(run_dir).entries() if n.role == "step"]
    found.sort(key=lambda n: n.step)
    steps = [n.step for n in found]
    if len(set(steps)) != len(steps):
        raise AmbiguousStepFileError(f"a step is held in two formats under {run_dir}: {steps}")
    if len(found) < last_k:
        raise InsufficientStepFilesError(
            f"swa.last_k={last_k} but parent retains only {len(found)} step files: {steps}"
        )
    return [n.path for n in found[-last_k:]]


def _step_of(path: Path) -> int:
    name = parse(path)
    assert name is not None and name.step is not None
    return name.step


@register_checkpoint_op(
    "swa",
    stage=LifecycleStage.CONSOLIDATE,
    config=SwaSchema,
    report=AveragingReport,
    loaders=("train", "val"),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class Swa:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Mean of the last ``last_k`` step files in streaming order, then norm-statistic recompute.

        SPEC-LIFECYCLE-001 C2. Output ``models["generator"]`` plus
        ``ops["swa"] = {"ingredient_steps": LongTensor}``; raises when the barrier between the
        first and last file exceeds the threshold. First and last file stay resident for the
        barrier, the rest stream one at a time; one host sync per scored candidate.
        """
        cfg: SwaSchema = ctx.config  # type: ignore[assignment]
        run_dir = run_dir_of(ctx.source_paths[0])
        if run_dir is None:
            raise ValueError(
                f"{ctx.source_paths[0]} is not <run>/checkpoints/<name>; swa needs a run directory"
            )
        paths = swa_ingredient_paths(run_dir, cfg.last_k)
        metric = cfg.selection.metric
        last = support.file_snapshot(ctx, paths[-1])  # the newest knots fit the inputs best
        first = state_on_grids_of(ctx.model, support.file_snapshot(ctx, paths[0]), last)
        barrier = support.barrier_between(
            ctx, first, last, metric=metric, grid=cfg.barrier.grid_points,
            num_batches=cfg.barrier.num_batches,
        )  # fmt: skip
        if support.exceeds(barrier, cfg):
            raise BarrierRefusedError(
                f"swa: barrier {barrier.relative:.4g} between steps {_step_of(paths[0])} and "
                f"{_step_of(paths[-1])} exceeds max_relative={cfg.barrier.max_relative}"
            )
        averager = WeightAverager(ctx.model)
        averager.add(first)
        for path in paths[1:-1]:
            averager.add(state_on_grids_of(ctx.model, support.file_snapshot(ctx, path), last))
        averager.add(last)
        steps = torch.tensor([_step_of(p) for p in paths], dtype=torch.long)
        state, report = support.averaged_output(
            ctx, averager.module.state_dict(), source_index=0, metric=metric,
            bn_batches=cfg.bn_recompute_batches, score_batches=cfg.selection.num_batches,
            ops={**ctx.sources[0].get("ops", {}), "swa": {"ingredient_steps": steps}},
            ingredients=tuple(p.name for p in paths), barrier=barrier,
        )  # fmt: skip
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]
